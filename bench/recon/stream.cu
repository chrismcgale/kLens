#include "stream.h"
#include "coils.cuh"
#include <cstring>
#include <cufinufft.h>
#include <numbers>

using klens::Shape;
using klens::voxels;
using klens::gpu::Buffer;
using klens::gpu::check;

namespace {

void check_fi(int e) {
    if (e) throw std::runtime_error("cuFINUFFT error " + std::to_string(e));
}
void check_fft(cufftResult r) {
    if (r != CUFFT_SUCCESS) throw std::runtime_error("cuFFT error " + std::to_string(int(r)));
}

struct Klens : Stream {
    klens::RealTime engine;
    Klens(const StreamSettings& s, const C* maps) : engine(s, maps) {}
    void add(const klens::RealTime::Batch& b) override { engine.add(b); }
    void reconstruct(C* image) override { engine.reconstruct(image); }
};

class Plan {
public:
    // fft_order: lag 0 at index 0.
    Plan(int type, Shape n, int transforms, double tolerance, StreamOptions s, bool fft_order) {
        cufinufft_opts o;
        cufinufft_default_opts(&o);
        o.upsampfac = s.upsampling;
        o.modeord = fft_order;
        if (type == 1) o.gpu_method = s.spread_method;
        const int64_t modes[3] = {n[2], n[1], n[0]};
        check_fi(cufinufftf_makeplan(type, n[0] == 1 ? 2 : 3, modes, type == 1 ? 1 : -1, transforms,
                                     float(tolerance), &plan_, &o));
        flat_ = n[0] == 1;
    }
    ~Plan() { cufinufftf_destroy(plan_); }
    void points(std::size_t m, float* k) {  // k: k0, k1, k2 in radians
        check_fi(cufinufftf_setpts(plan_, int64_t(m), k + 2 * m, k + m, flat_ ? nullptr : k, 0, nullptr,
                                   nullptr, nullptr));
    }
    void run(C* samples, C* image) { check_fi(cufinufftf_execute(plan_, samples, image)); }

private:
    cufinufftf_plan plan_{};
    bool flat_;
};

__global__ void clear_samples(C* d, float* w, std::size_t n, int coils) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * coils) return;
    d[i] = {0, 0};
    if (i < n) w[i] = 0;
}

// The window in a ring on the card, and the parts that both baselines share.
class Baseline : public Stream {
public:
    Baseline(const StreamSettings& s, const C* maps, StreamOptions o)
        : s_(s), m_(std::size_t(s.window) * s.batch), n_(voxels(s.n)),
          maps_(std::vector<C>(maps, maps + n_ * s.coils)), k_(3 * m_), w_(m_), d_(m_ * s.coils),
          strengths_(m_ * s.coils), images_(n_ * s.coils), b_(n_), x_(n_), cg_(n_, s.iterations),
          type1_(1, s.n, s.coils, s.tolerance, o, false),
          upload_(std::size_t(s.batch) * (4 + 2 * s.coils)), download_(n_) {
        k_.zero();
        x_.zero();
        clear_samples<<<blocks_for(d_.size()), 256>>>(d_.get(), w_.get(), m_, s.coils);
    }
    void add(const klens::RealTime::Batch& batch) override {
        const std::size_t n = s_.batch, at = std::size_t(added_++ % s_.window) * n;
        check(cudaStreamSynchronize(nullptr), "earlier batch");
        float* up = upload_.get();
        const float* from[4] = {batch.k0, batch.k1, batch.k2, batch.weights};
        for (int a = 0; a < 4; ++a, up += n) {
            const float unit = a < 3 ? 2 * std::numbers::pi_v<float> : 1.0f;
            for (std::size_t i = 0; i < n; ++i) up[i] = unit * from[a][i];
            send(a < 3 ? k_.get() + a * m_ + at : w_.get() + at, up, n);
        }
        std::memcpy(up, batch.samples, n * s_.coils * sizeof(C));
        for (int c = 0; c < s_.coils; ++c)
            send(d_.get() + c * m_ + at, reinterpret_cast<C*>(up) + c * n, n);
    }
    void reconstruct(C* image) override {
        type1_.points(m_, k_.get());
        prepare();
        check(cudaMemcpyAsync(strengths_.get(), d_.get(), d_.size() * sizeof(C),
                              cudaMemcpyDeviceToDevice), "copy");
        times_real<<<blocks_for(d_.size()), 256>>>(strengths_.get(), w_.get(), m_, s_.coils);
        type1_.run(strengths_.get(), images_.get());
        check(cudaMemsetAsync(b_.get(), 0, n_ * sizeof(C)), "memset");
        add_conj_map<<<blocks_for(n_), 256>>>(images_.get(), maps_.get(), n_, s_.coils, b_.get());
        cg_.solve([&](const C* in, C* out) { normal(in, out); }, b_.get(), s_.lambda, s_.iterations,
                  x_.get());
        check(cudaMemcpyAsync(download_.get(), x_.get(), n_ * sizeof(C), cudaMemcpyDeviceToHost),
              "download");
        check(cudaStreamSynchronize(nullptr), "frame");
        std::memcpy(image, download_.get(), n_ * sizeof(C));
    }

protected:
    virtual void prepare() = 0;
    virtual void normal(const C* x, C* y) = 0;
    template <class T> void send(T* to, const T* from, std::size_t n) {
        check(cudaMemcpyAsync(to, from, n * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    StreamSettings s_;
    std::size_t m_, n_;
    long added_ = 0;
    Buffer<C> maps_;
    Buffer<float> k_, w_;
    Buffer<C> d_, strengths_, images_, b_, x_;
    klens::WarmStartCg cg_;
    Plan type1_;
    klens::gpu::PinnedBuffer<float> upload_;
    klens::gpu::PinnedBuffer<C> download_;
};

class Pair : public Baseline {
public:
    Pair(const StreamSettings& s, const C* maps, StreamOptions o)
        : Baseline(s, maps, o), type2_(2, s.n, s.coils, s.tolerance, o, false) {}

private:
    void prepare() override { type2_.points(m_, k_.get()); }
    void normal(const C* x, C* y) override {
        times_map<<<blocks_for(images_.size()), 256>>>(x, maps_.get(), n_, s_.coils, images_.get());
        type2_.run(strengths_.get(), images_.get());
        times_real<<<blocks_for(d_.size()), 256>>>(strengths_.get(), w_.get(), m_, s_.coils);
        type1_.run(strengths_.get(), images_.get());
        check(cudaMemsetAsync(y, 0, n_ * sizeof(C)), "memset");
        add_conj_map<<<blocks_for(n_), 256>>>(images_.get(), maps_.get(), n_, s_.coils, y);
    }
    Plan type2_;
};

struct Size {
    int n[3], l[3];
};

__global__ void complex_of(const float* w, std::size_t n, C* out) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = {w[i], 0};
}
__global__ void real_of(const C* in, float scale, std::size_t n, float* out) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = scale * in[i].x;
}
__device__ std::size_t grid_cell(std::size_t at, const Size& g) {
    const int i2 = at % g.n[2], i1 = at / g.n[2] % g.n[1], i0 = at / g.n[2] / g.n[1];
    return (std::size_t(i0) * g.l[1] + i1) * g.l[2] + i2;
}
__global__ void pad(const C* x, const C* maps, std::size_t n, std::size_t l, int coils, Size g, C* grid) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * coils) return;
    const C a = x[i % n], s = maps[i];
    grid[i / n * l + grid_cell(i % n, g)] = {a.x * s.x - a.y * s.y, a.x * s.y + a.y * s.x};
}
__global__ void crop(const C* grid, const C* maps, std::size_t n, std::size_t l, int coils, Size g, C* y) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const std::size_t cell = grid_cell(i, g);
    C sum = {0, 0};
    for (int c = 0; c < coils; ++c) {
        const C a = grid[c * l + cell], s = maps[c * n + i];
        sum.x += a.x * s.x + a.y * s.y;
        sum.y += a.y * s.x - a.x * s.y;
    }
    y[i] = sum;
}

Shape twice(Shape n) { return {n[0] == 1 ? 1 : 2 * n[0], 2 * n[1], 2 * n[2]}; }

class PaddedStream : public Baseline {
public:
    PaddedStream(const StreamSettings& s, const C* maps, StreamOptions o)
        : Baseline(s, maps, o), l_(twice(s.n)), cells_(voxels(l_)),
          size_{{s.n[0], s.n[1], s.n[2]}, {l_[0], l_[1], l_[2]}},
          psf_(1, l_, 1, s.tolerance, o, true), grid_(cells_ * s.coils), kernel_(cells_) {
        const int flat = l_[0] == 1;
        for (int batch : {1, s.coils})
            check_fft(cufftPlanMany(batch == 1 ? &one_ : &all_, 3 - flat, l_.data() + flat, nullptr, 1, 0,
                                    nullptr, 1, 0, CUFFT_C2C, batch));
        if (s.coils == 1) all_ = one_;
    }
    ~PaddedStream() override {
        if (all_ != one_) cufftDestroy(all_);
        cufftDestroy(one_);
    }

private:
    void prepare() override {
        psf_.points(m_, k_.get());
        complex_of<<<blocks_for(m_), 256>>>(w_.get(), m_, strengths_.get());
        psf_.run(strengths_.get(), grid_.get());
        check_fft(cufftExecC2C(one_, grid_.get(), grid_.get(), CUFFT_FORWARD));
        real_of<<<blocks_for(cells_), 256>>>(grid_.get(), float(1.0 / double(cells_)), cells_,
                                             kernel_.get());
    }
    void normal(const C* x, C* y) override {
        check(cudaMemsetAsync(grid_.get(), 0, grid_.size() * sizeof(C)), "memset");
        pad<<<blocks_for(n_ * s_.coils), 256>>>(x, maps_.get(), n_, cells_, s_.coils, size_, grid_.get());
        check_fft(cufftExecC2C(all_, grid_.get(), grid_.get(), CUFFT_FORWARD));
        times_real<<<blocks_for(grid_.size()), 256>>>(grid_.get(), kernel_.get(), cells_, s_.coils);
        check_fft(cufftExecC2C(all_, grid_.get(), grid_.get(), CUFFT_INVERSE));
        crop<<<blocks_for(n_), 256>>>(grid_.get(), maps_.get(), n_, cells_, s_.coils, size_, y);
    }
    Shape l_;
    std::size_t cells_;
    Size size_;
    Plan psf_;
    Buffer<C> grid_;
    Buffer<float> kernel_;
    cufftHandle one_ = 0, all_ = 0;
};

}  // namespace

std::unique_ptr<Stream> make_klens_stream(const StreamSettings& s, const C* maps) {
    return std::make_unique<Klens>(s, maps);
}
std::unique_ptr<Stream> make_pair_stream(const StreamSettings& s, const C* maps, StreamOptions o) {
    return std::make_unique<Pair>(s, maps, o);
}
std::unique_ptr<Stream> make_padded_stream(const StreamSettings& s, const C* maps, StreamOptions o) {
    return std::make_unique<PaddedStream>(s, maps, o);
}
