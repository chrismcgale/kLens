#include "realtime.h"
#include "spread.cuh"
#include <cstring>

// CG needs two things from the samples of the window: the right-hand side b = sum of
// conj(S_c) A^H W d_c, and the point spread function of the trajectory, which gives the kernel of
// NormalOp. Both are sums over samples. So the grids on which the samples are spread are kept, and
// each batch adds its samples and subtracts the oldest ones. The cost does not depend on the window.
//
// The sums are in double precision. In single precision the rounding errors of many thousand
// additions and subtractions stay in the sums and become visible in the image.

namespace klens {
namespace {

using C = cufftComplex;
using namespace spreading;
constexpr int kThreads = 256;

int blocks_for(std::size_t n) { return int((n + kThreads - 1) / kThreads); }
void check_fft(cufftResult r) {
    if (r != CUFFT_SUCCESS) throw std::runtime_error("cuFFT error " + std::to_string(int(r)));
}

struct Size {
    int n[3];
};
struct Points {  // on the card
    const float *k0, *k1, *k2, *w;
};

// Calls f(cell, value of the spreading function) for the footprint of point m. A slice has one cell
// on axis 0.
template <int W, class F>
__device__ __forceinline__ void footprint(const Points& p, int m, const Grid& g, const F& f) {
    float w0[W] = {1.0f}, w1[W], w2[W];
    int f0 = 0, count0 = 1;
    if (g.n[0] > 1) {
        f0 = weights<W>(g, fold(p.k0[m], g.n[0]), w0);
        count0 = W;
    }
    const int f1 = weights<W>(g, fold(p.k1[m], g.n[1]), w1);
    const int f2 = weights<W>(g, fold(p.k2[m], g.n[2]), w2);
    for (int a = 0; a < count0; ++a)
        for (int b = 0; b < W; ++b) {
            const std::size_t row =
                (std::size_t(wrap(f0 + a, g.n[0])) * g.n[1] + wrap(f1 + b, g.n[1])) * g.n[2];
            const float ab = w0[a] * w1[b];
            for (int c = 0; c < W; ++c) f(row + wrap(f2 + c, g.n[2]), ab * w2[c]);
        }
}

// A batch has few points, so a sort costs more than the atomics.
template <int W>
__global__ void spread_samples(Points p, const C* samples, int count, int coils, Grid g, float sign,
                               std::size_t cells, cufftDoubleComplex* grid) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count * coils) return;
    const int m = at % count, coil = at / count;
    const float s = sign * p.w[m];
    const C d = {s * samples[at].x, s * samples[at].y};
    grid += coil * cells;
    footprint<W>(p, m, g, [&](std::size_t cell, float v) {
        atomicAdd(&grid[cell].x, double(v * d.x));
        atomicAdd(&grid[cell].y, double(v * d.y));
    });
}

template <int W>
__global__ void spread_weights(Points p, int count, Grid g, float sign, double* grid) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= count) return;
    const float s = sign * p.w[m];
    footprint<W>(p, m, g, [&](std::size_t cell, float v) { atomicAdd(&grid[cell], double(s * v)); });
}

__global__ void to_single(const cufftDoubleComplex* in, std::size_t count, C* out) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = {float(in[i].x), float(in[i].y)};
}

// The lines of a real FFT in place have room for n / 2 + 1 complex values.
__global__ void to_single_lines(const double* in, std::size_t count, int n, float* out) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i / n * (n / 2 + 1) * 2 + i % n] = float(in[i]);
}

// b = sum over coils of conj(S_c) x corrected image of coil c
__global__ void combine(const C* grid, std::size_t cells, const C* maps, int coils, Size size, Grid g,
                        const float* c0, const float* c1, const float* c2, C* b) {
    const std::size_t at = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int* n = size.n;
    const std::size_t count = std::size_t(n[0]) * n[1] * n[2];
    if (at >= count) return;
    const int i2 = at % n[2], i1 = at / n[2] % n[1], i0 = at / n[2] / n[1];
    const int j0 = wrap(i0 - n[0] / 2, g.n[0]), j1 = wrap(i1 - n[1] / 2, g.n[1]),
              j2 = wrap(i2 - n[2] / 2, g.n[2]);
    const std::size_t cell = (std::size_t(j0) * g.n[1] + j1) * g.n[2] + j2;
    C sum = {0, 0};
    for (int c = 0; c < coils; ++c) {
        const C v = grid[c * cells + cell], s = maps ? maps[c * count + at] : C{1, 0};
        sum.x += v.x * s.x + v.y * s.y;
        sum.y += v.y * s.x - v.x * s.y;
    }
    const float c = c0[i0] * c1[i1] * c2[i2];
    b[at] = {c * sum.x, c * sum.y};
}

// Takes the lags |l| < n from the transform of the real grid, corrects them, and puts them on the
// padded grid. Both arrays hold half of axis 2. The other lags have no effect on the image.
__global__ void crop_lags(const C* in, Size size, Grid g, Size padded, const float* c0,
                          const float* c1, const float* c2, float scale, C* out) {
    const std::size_t at = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int *n = size.n, *m = padded.n, half = m[2] / 2 + 1;
    if (at >= std::size_t(m[0]) * m[1] * half) return;
    const int l2 = at % half, i1 = at / half % m[1], i0 = at / half / m[1];
    const int l0 = i0 > m[0] / 2 ? i0 - m[0] : i0, l1 = i1 > m[1] / 2 ? i1 - m[1] : i1;
    if (abs(l0) >= n[0] || abs(l1) >= n[1] || l2 >= n[2]) {
        out[at] = {0, 0};
        return;
    }
    const C v = in[(std::size_t(wrap(l0, g.n[0])) * g.n[1] + wrap(l1, g.n[1])) * (g.n[2] / 2 + 1) + l2];
    const float c = scale * (n[0] == 1 ? 1.0f : c0[l0 + n[0]]) * c1[l1 + n[1]] * c2[l2 + n[2]];
    out[at] = {c * v.x, c * v.y};
}

struct Transform {  // a grid, the spreading function and its correction
    Grid g{};
    std::array<gpu::Buffer<float>, 3> correct;
    std::size_t cells = 0;
    // `size` is the number of output values on each axis. An axis of one value has one cell.
    Transform(Shape size, double tolerance) {
        const double beta = set_function(g, tolerance, 1.25);
        for (int a = 0; a < 3; ++a) {
            const bool flat = size[a] == 1;
            g.n[a] = flat ? 1 : fine_length(size[a], 1.25, g.w);
            correct[a] = gpu::Buffer<float>(flat ? std::vector<float>{1.0f}
                                                 : correction(size[a], g.n[a], g.w, beta));
        }
        cells = std::size_t(g.n[0]) * g.n[1] * g.n[2];
    }
};

Shape lags(Shape n) {  // -n ... n - 1
    return {n[0] == 1 ? 1 : 2 * n[0], 2 * n[1], 2 * n[2]};
}

class Plan {
public:
    Plan(const Grid& g, cufftType type, int batch) { make(g.n, type, batch); }
    Plan(Shape n, cufftType type) { make(n.data(), type, 1); }
    ~Plan() { cufftDestroy(id); }
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
    cufftHandle id = 0;

private:
    void make(const int* n, cufftType type, int batch) {
        const int flat = n[0] == 1;
        check_fft(cufftPlanMany(&id, 3 - flat, const_cast<int*>(n) + flat, nullptr, 1, 0, nullptr, 1,
                                0, type, batch));
    }
};

struct Sums {  // the samples of some batches, on the two grids
    gpu::Buffer<cufftDoubleComplex> data;  // coils x cells
    gpu::Buffer<double> psf;
    Sums(std::size_t data_cells, std::size_t psf_cells) : data(data_cells), psf(psf_cells) {
        data.zero();
        psf.zero();
    }
};

}  // namespace

struct RealTime::Impl {
    Settings s;
    gpu::Buffer<C> maps;
    NormalOp normal;
    Transform data, psf;
    Plan data_fft, psf_fft, kernel_fft;
    Sums sums;
    // The batches of the window in a ring.
    gpu::Buffer<float> path;  // window x (k0, k1, k2, w) x batch
    gpu::Buffer<C> samples;   // window x coils x batch
    long added = 0;
    gpu::Buffer<C> images;     // coils x cells
    gpu::Buffer<C> half, lag;  // half spectra: of the PSF grid, and of the padded grid
    gpu::Buffer<float> spectrum;
    gpu::Buffer<C> b, x;
    WarmStartCg cg;
    gpu::PinnedBuffer<float> upload;
    gpu::PinnedBuffer<C> download;

    explicit Impl(const Settings& s)
        : s(s), normal(s.n), data(s.n, s.tolerance), psf(lags(s.n), s.tolerance),
          data_fft(data.g, CUFFT_C2C, s.coils), psf_fft(psf.g, CUFFT_R2C, 1),
          kernel_fft(normal.padded(), CUFFT_C2R), sums(data.cells * s.coils, psf.cells), path(std::size_t(4) * s.window * s.batch),
          samples(std::size_t(s.window) * s.coils * s.batch), images(data.cells * s.coils),
          half(std::size_t(psf.g.n[0]) * psf.g.n[1] * (psf.g.n[2] / 2 + 1)),
          lag(std::size_t(normal.padded()[0]) * normal.padded()[1] * (normal.padded()[2] / 2 + 1)),
          spectrum(voxels(normal.padded())), b(voxels(s.n)), x(voxels(s.n)),
          cg(voxels(s.n), s.iterations), upload(std::size_t(s.batch) * (4 + 2 * s.coils)),
          download(voxels(s.n)) {
        x.zero();
    }

    void spread(int slot, float sign) {
        const float* p = path.get() + std::size_t(4) * slot * s.batch;
        const Points points{p, p + s.batch, p + 2 * s.batch, p + 3 * s.batch};
        const C* d = samples.get() + std::size_t(slot) * s.coils * s.batch;
        with_width(data.g.w, [&](auto width) {
            constexpr int W = decltype(width)::value;
            spread_samples<W><<<blocks_for(std::size_t(s.batch) * s.coils), kThreads>>>(
                points, d, s.batch, s.coils, data.g, sign, data.cells, sums.data.get());
            spread_weights<W><<<blocks_for(s.batch), kThreads>>>(points, s.batch, psf.g, sign,
                                                                 sums.psf.get());
        });
        gpu::check(cudaGetLastError(), "launch");
    }
};

RealTime::RealTime(const Settings& s, const C* maps) {
    if (s.batch < 1 || s.window < 1 || s.coils < 1 || s.iterations < 1)
        throw std::invalid_argument("bad real-time settings");
    if (!maps && s.coils != 1) throw std::invalid_argument("coils without maps");
    if (std::size_t(s.batch) * s.coils > std::size_t(1) << 30)
        throw std::invalid_argument("batch too large");
    impl_ = std::make_unique<Impl>(s);
    if (maps) impl_->maps = gpu::Buffer<C>(std::vector<C>(maps, maps + s.coils * voxels(s.n)));
    gpu::check(cudaDeviceSynchronize(), "real-time set-up");
}

RealTime::~RealTime() = default;

void RealTime::add(const Batch& batch) {
    Impl& r = *impl_;
    const std::size_t n = r.s.batch;
    gpu::check(cudaStreamSynchronize(nullptr), "earlier batch");  // it may still read `upload`
    float* up = r.upload.get();
    for (const float* from : {batch.k0, batch.k1, batch.k2, batch.weights}) {
        std::memcpy(up, from, n * sizeof(float));
        up += n;
    }
    std::memcpy(up, batch.samples, n * r.s.coils * sizeof(C));

    const int slot = int(r.added % r.s.window);
    if (r.added >= r.s.window) r.spread(slot, -1.0f);
    gpu::check(cudaMemcpyAsync(r.path.get() + 4 * n * slot, r.upload.get(), 4 * n * sizeof(float),
                               cudaMemcpyHostToDevice), "upload");
    gpu::check(cudaMemcpyAsync(r.samples.get() + n * r.s.coils * slot, up,
                               n * r.s.coils * sizeof(C), cudaMemcpyHostToDevice), "upload");
    r.spread(slot, 1.0f);
    ++r.added;
}

void RealTime::reconstruct(C* image) {
    Impl& r = *impl_;
    const Size size{{r.s.n[0], r.s.n[1], r.s.n[2]}};
    const Shape m = r.normal.padded();
    float* const lines = reinterpret_cast<float*>(r.half.get());
    to_single_lines<<<blocks_for(r.psf.cells), kThreads>>>(r.sums.psf.get(), r.psf.cells,
                                                           r.psf.g.n[2], lines);
    check_fft(cufftExecR2C(r.psf_fft.id, lines, r.half.get()));
    crop_lags<<<blocks_for(r.lag.size()), kThreads>>>(
        r.half.get(), size, r.psf.g, Size{{m[0], m[1], m[2]}}, r.psf.correct[0].get(),
        r.psf.correct[1].get(), r.psf.correct[2].get(), float(1.0 / double(voxels(m))), r.lag.get());
    check_fft(cufftExecC2R(r.kernel_fft.id, r.lag.get(), r.spectrum.get()));
    r.normal.set_kernel(r.spectrum.get());

    to_single<<<blocks_for(r.images.size()), kThreads>>>(r.sums.data.get(), r.images.size(),
                                                         r.images.get());
    check_fft(cufftExecC2C(r.data_fft.id, r.images.get(), r.images.get(), CUFFT_INVERSE));
    combine<<<blocks_for(r.b.size()), kThreads>>>(
        r.images.get(), r.data.cells, r.maps.get(), r.s.coils, size, r.data.g,
        r.data.correct[0].get(), r.data.correct[1].get(), r.data.correct[2].get(), r.b.get());
    gpu::check(cudaGetLastError(), "launch");
    r.cg.solve([&](const C* in, C* out) { r.normal.apply(in, r.maps.get(), r.s.coils, out); },
               r.b.get(), r.s.lambda, r.s.iterations, r.x.get());
    gpu::check(cudaMemcpyAsync(r.download.get(), r.x.get(), r.x.size() * sizeof(C),
                               cudaMemcpyDeviceToHost), "download");
    gpu::check(cudaStreamSynchronize(nullptr), "reconstruction");
    std::memcpy(image, r.download.get(), r.x.size() * sizeof(C));
}

}  // namespace klens
