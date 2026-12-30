#include "nufft.h"
#include "radix.cuh"
#include <algorithm>
#include <cmath>
#include <numbers>

// A^H W A without the padded grid.
//
// The operator is a convolution, exact on a circle of 2P points on each axis if P >= n. The usual
// method pads the image to 2P, transforms, multiplies by the kernel and transforms back. In the
// padded grid 7/8 of the input is zero, and 7/8 of the output is thrown away.
//
// One axis: a sequence x of length P that is padded to 2P has the even and odd frequencies
//
//   X[2q + s] = FFT_P( x[i] h[i]^s )[q],    h[i] = exp(-j pi i / P),    s = 0, 1
//
// so two FFTs of length P replace the one of length 2P, and no zero is stored or read
// (Bowman and Roberts, SIAM J. Sci. Comput. 2011; BART does the same split per volume). Here:
//
//   1. forward on axis 0, all columns           n0 n1 n2      ->  2P0 n1 n2     (work_)
//      then for each group of planes q0:
//   2.   forward on axis 1                      n1 n2         ->  2P1 n2        (plane_)
//   3.   axis 2: forward, kernel, inverse, in one pass with both halves in shared memory
//   4.   inverse on axis 1                      2P1 n2        ->  n1 n2
//   5. inverse on axis 0, times conj(map), added to y
//
// A group of planes is small enough to stay in the L2 cache during steps 2 to 4.
//
// For one plane (n0 = 1) there is no axis 0. All coils then go through steps 2 to 4 together, with
// one kernel.
//
// The forward FFT is decimation in frequency and leaves its output in digit-reversed order. The
// inverse is decimation in time and takes that order. Nothing is reordered: the kernel is stored
// in the same order. Each stage works in place in shared memory.

namespace klens {
namespace {

using namespace fft;

template <int N_, int R0_, int R1_, int R2_ = 1> struct Plan {
    static_assert(N_ == R0_ * R1_ * R2_);
    static constexpr int N = N_, R0 = R0_, R1 = R1_, R2 = R2_;
    static constexpr int kLast = R2 > 1 ? R2 : R1;
};

// X(N, R0, R1, R2)
#define KLENS_PLANS(X)                                                                        \
    X(16, 4, 4, 1) X(32, 8, 4, 1) X(48, 8, 6, 1) X(64, 8, 8, 1) X(72, 9, 8, 1) X(80, 5, 4, 4)     \
    X(96, 6, 4, 4) X(112, 7, 4, 4) X(128, 8, 4, 4) X(144, 9, 4, 4) X(160, 8, 5, 4)               \
    X(180, 6, 6, 5) X(192, 8, 6, 4) X(216, 6, 6, 6) X(224, 8, 7, 4) X(240, 8, 6, 5)              \
    X(256, 8, 8, 4) X(288, 8, 6, 6) X(320, 8, 8, 5) X(360, 9, 8, 5) X(384, 8, 8, 6)              \
    X(432, 9, 8, 6) X(448, 8, 8, 7) X(504, 9, 8, 7) X(512, 8, 8, 8) X(576, 9, 8, 8)

constexpr int kStridedLines = 8;     // columns in one block; 8 complex values are 64 bytes
constexpr int kContiguousLines = 4;  // lines in one block
constexpr int kThreads = 256;

// table[k] = exp(-j pi k / N) for k < 2N, so h[i] = table[i] and exp(-2 pi j k / N) = table[2k].

// One butterfly of a stage that is neither first nor last, on both halves of every line.
template <int N, int R, int S> KLENS_FN void middle_stage(C* buf, int lines, int n, const C* table) {
    const int m = n / R, total = 2 * lines * (N / R);
    for (int b = threadIdx.x; b < total; b += blockDim.x) {
        const int line = b / (N / R), q = b % (N / R);
        const int j = q % m, base = line * N + (q / m) * n + j;
        C a[R], w[R];
        powers<R>(table[2 * j * (N / n)], w);
        for (int i = 0; i < R; ++i) a[i] = buf[base + i * m];
        if constexpr (S > 0)
            for (int i = 1; i < R; ++i) a[i] = mul_conj(a[i], w[i]);
        Dft<R, S>::run(a);
        if constexpr (S < 0)
            for (int i = 1; i < R; ++i) a[i] = mul(a[i], w[i]);
        for (int i = 0; i < R; ++i) buf[base + i * m] = a[i];
    }
    __syncthreads();
}

// First forward stage: makes both halves from one read of the input values v[i] = x[j + i m].
// The odd half needs x h, and h[j + i m] = h[j] exp(-j pi i / R).
template <class P> KLENS_FN void split(C* v, int j, const C* table, C* even, C* odd) {
    constexpr int R = P::R0, m = P::N / R;
    const C h = table[j];
    C u[R], w[R];
    powers<R>(mul(h, h), w);
    shift_half<R>(v, u);
    Dft<R, -1>::run(v);
    Dft<R, -1>::run(u);
    for (int i = 0; i < R; ++i) {
        even[j + i * m] = i ? mul(v[i], w[i]) : v[i];
        odd[j + i * m] = mul(u[i], i ? mul(h, w[i]) : h);
    }
}

// Last inverse stage: joins both halves into the first N values of the padded result.
template <class P> KLENS_FN void join(const C* even, const C* odd, int j, const C* table, C* v) {
    constexpr int R = P::R0, m = P::N / R;
    const C h = table[j];
    C u[R], w[R];
    powers<R>(mul(h, h), w);
    for (int i = 0; i < R; ++i) {
        v[i] = i ? mul_conj(even[j + i * m], w[i]) : even[j];
        u[i] = mul_conj(odd[j + i * m], i ? mul(h, w[i]) : h);
    }
    Dft<R, 1>::run(v);
    Dft<R, 1>::run(u);
    add_shifted_half<R>(u, v);
}

// Steps 1 and 2. in: batch x n x columns, out: batch x 2N x columns.
template <class P, bool kMap>
__global__ void forward_strided(const C* in, const C* map, C* out, int n, int columns,
                                const C* table) {
    constexpr int N = P::N, L = kStridedLines, m = N / P::R0;
    extern __shared__ C buf[];
    const int groups = (columns + L - 1) / L;
    const int batch = blockIdx.x / groups, c0 = (blockIdx.x % groups) * L;
    in += std::size_t(batch) * n * columns;
    out += std::size_t(batch) * 2 * N * columns;
    for (int b = threadIdx.x; b < L * m; b += blockDim.x) {
        const int c = b % L, j = b / L;
        C v[P::R0];
        for (int i = 0; i < P::R0; ++i) {
            const int row = j + i * m;
            v[i] = {0, 0};
            if (row < n && c0 + c < columns) {
                const int at = row * columns + c0 + c;
                v[i] = in[at];
                if constexpr (kMap) v[i] = mul(v[i], map[at]);
            }
        }
        split<P>(v, j, table, buf + c * N, buf + (L + c) * N);
    }
    __syncthreads();
    if constexpr (P::R2 > 1) middle_stage<N, P::R1, -1>(buf, L, m, table);
    constexpr int R = P::kLast;
    for (int b = threadIdx.x; b < 2 * L * (N / R); b += blockDim.x) {
        const int c = b % L, half = b / L % 2, p = b / (2 * L) * R;
        if (c0 + c >= columns) continue;
        C a[R];
        for (int i = 0; i < R; ++i) a[i] = buf[(half * L + c) * N + p + i];
        Dft<R, -1>::run(a);
        for (int i = 0; i < R; ++i) out[(half * N + p + i) * columns + c0 + c] = a[i];
    }
}

// Steps 4 and 5. in: batch x 2N x columns, out: batch x n x columns.
template <class P, bool kMap, bool kAdd>
__global__ void inverse_strided(const C* in, const C* map, C* out, int n, int columns,
                                const C* table) {
    constexpr int N = P::N, L = kStridedLines, m = N / P::R0;
    extern __shared__ C buf[];
    const int groups = (columns + L - 1) / L;
    const int batch = blockIdx.x / groups, c0 = (blockIdx.x % groups) * L;
    in += std::size_t(batch) * 2 * N * columns;
    out += std::size_t(batch) * n * columns;
    constexpr int R = P::kLast;
    for (int b = threadIdx.x; b < 2 * L * (N / R); b += blockDim.x) {
        const int c = b % L, half = b / L % 2, p = b / (2 * L) * R;
        if (c0 + c >= columns) continue;
        C a[R];
        for (int i = 0; i < R; ++i) a[i] = in[(half * N + p + i) * columns + c0 + c];
        Dft<R, 1>::run(a);
        for (int i = 0; i < R; ++i) buf[(half * L + c) * N + p + i] = a[i];
    }
    __syncthreads();
    if constexpr (P::R2 > 1) middle_stage<N, P::R1, 1>(buf, L, m, table);
    for (int b = threadIdx.x; b < L * m; b += blockDim.x) {
        const int c = b % L, j = b / L;
        if (c0 + c >= columns) continue;
        C v[P::R0];
        join<P>(buf + c * N, buf + (L + c) * N, j, table, v);
        for (int i = 0; i < P::R0; ++i) {
            const int row = j + i * m;
            if (row >= n) continue;
            const int at = row * columns + c0 + c;
            if constexpr (kMap) v[i] = mul_conj(v[i], map[at]);
            if constexpr (kAdd) v[i] = v[i] + out[at];
            out[at] = v[i];
        }
    }
}

// Step 3, in place. data: lines x n, kernel: kernel_lines x 2N, used again for each batch.
// kernel_lines is a multiple of the lines in one block.
template <class P>
__global__ void convolve_lines(C* data, const float* kernel, int n, int lines, int kernel_lines,
                               const C* table) {
    constexpr int N = P::N, L = kContiguousLines, m = N / P::R0;
    extern __shared__ C buf[];
    const int l0 = blockIdx.x * L;
    const int here = min(L, lines - l0);
    data += std::size_t(l0) * n;
    kernel += std::size_t(l0 % kernel_lines) * 2 * N;
    for (int b = threadIdx.x; b < here * m; b += blockDim.x) {
        const int c = b / m, j = b % m;
        C v[P::R0];
        for (int i = 0; i < P::R0; ++i) {
            const int at = j + i * m;
            v[i] = at < n ? data[c * n + at] : C{0, 0};
        }
        split<P>(v, j, table, buf + c * N, buf + (L + c) * N);
    }
    __syncthreads();
    if constexpr (P::R2 > 1) middle_stage<N, P::R1, -1>(buf, L, m, table);
    constexpr int R = P::kLast;
    for (int b = threadIdx.x; b < 2 * here * (N / R); b += blockDim.x) {
        const int line = b / (N / R), p = b % (N / R) * R;
        const int half = line >= here, c = line - half * here;
        C* a0 = buf + (half * L + c) * N + p;
        const float* k = kernel + (c * 2 + half) * N + p;
        C a[R];
        for (int i = 0; i < R; ++i) a[i] = a0[i];
        Dft<R, -1>::run(a);
        for (int i = 0; i < R; ++i) a[i] = k[i] * a[i];
        Dft<R, 1>::run(a);
        for (int i = 0; i < R; ++i) a0[i] = a[i];
    }
    __syncthreads();
    if constexpr (P::R2 > 1) middle_stage<N, P::R1, 1>(buf, L, m, table);
    for (int b = threadIdx.x; b < here * m; b += blockDim.x) {
        const int c = b / m, j = b % m;
        C v[P::R0];
        join<P>(buf + c * N, buf + (L + c) * N, j, table, v);
        for (int i = 0; i < P::R0; ++i)
            if (j + i * m < n) data[c * n + j + i * m] = v[i];
    }
}

// Calls f with the Plan type for length N.
template <class F> void with_plan(int N, const F& f) {
    switch (N) {
#define KLENS_CASE(n, a, b, c) \
    case n: return f(Plan<n, a, b, c>{});
        KLENS_PLANS(KLENS_CASE)
#undef KLENS_CASE
    default: throw std::logic_error("no FFT plan for this length");
    }
}

template <class K, class... A> void launch(K kernel, int blocks, int shared_bytes, A... args) {
    // Above 48 KB a kernel must ask for its shared memory.
    gpu::check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    shared_bytes), "shared memory");
    kernel<<<blocks, kThreads, shared_bytes>>>(args...);
    gpu::check(cudaGetLastError(), "launch");
}

int column_blocks(int batch, int columns) {
    return batch * ((columns + kStridedLines - 1) / kStridedLines);
}

void run_forward(int N, const C* in, const C* map, C* out, int batch, int n, int columns,
                 const C* table) {
    with_plan(N, [&](auto plan) {
        using P = decltype(plan);
        const int bytes = 2 * kStridedLines * N * int(sizeof(C));
        launch(map ? forward_strided<P, true> : forward_strided<P, false>,
               column_blocks(batch, columns), bytes, in, map, out, n, columns, table);
    });
}

void run_inverse(int N, const C* in, const C* map, C* out, bool add, int batch, int n, int columns,
                 const C* table) {
    with_plan(N, [&](auto plan) {
        using P = decltype(plan);
        const int bytes = 2 * kStridedLines * N * int(sizeof(C));
        launch(map   ? inverse_strided<P, true, true>
               : add ? inverse_strided<P, false, true>
                     : inverse_strided<P, false, false>,
               column_blocks(batch, columns), bytes, in, map, out, n, columns, table);
    });
}

void run_convolve(int N, C* data, const float* kernel, int n, int lines, int kernel_lines,
                  const C* table) {
    with_plan(N, [&](auto plan) {
        using P = decltype(plan);
        launch(convolve_lines<P>, (lines + kContiguousLines - 1) / kContiguousLines,
               2 * kContiguousLines * N * int(sizeof(C)), data, kernel, n, lines, kernel_lines,
               table);
    });
}

// One plane: out[c] = x S_c, and y = sum over c of conj(S_c) in[c].
__global__ void times_maps(const C* x, const C* maps, int voxels, int coils, C* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= voxels * coils) return;
    out[i] = maps ? mul(x[i % voxels], maps[i]) : x[i];
}

__global__ void combine_coils(const C* in, const C* maps, int voxels, int coils, C* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= voxels) return;
    C sum = {0, 0};
    for (int c = 0; c < coils; ++c) {
        const C v = in[c * voxels + i];
        sum = sum + (maps ? mul_conj(v, maps[c * voxels + i]) : v);
    }
    y[i] = sum;
}

// frequency[p] for the digit-reversed position p.
std::vector<int> digit_order(int N) {
    std::vector<int> frequency(N);
    if (N == 1) return frequency;
    with_plan(N, [&](auto plan) {
        using P = decltype(plan);
        for (int a = 0; a < P::R0; ++a)
            for (int b = 0; b < P::R1; ++b)
                for (int c = 0; c < P::R2; ++c)
                    frequency[(a * P::R1 + b) * P::R2 + c] = a + P::R0 * (b + P::R1 * c);
    });
    return frequency;
}

std::vector<C> half_circle(int N) {
    std::vector<C> t(2 * N);
    for (int k = 0; k < 2 * N; ++k) {
        const double a = std::numbers::pi * k / N;
        t[k] = {float(std::cos(a)), float(-std::sin(a))};
    }
    return t;
}

// ---- Set-up of the kernel ----

// strengths = w exp(+j 2 pi k . shift): moves the output window of a type 1 transform.
__global__ void shift_strengths(const float* k0, const float* k1, const float* k2, const float* w,
                                int count, float s0, float s1, float s2, C* out) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= count) return;
    // Each product is reduced to one cycle before the sum, to keep the digits.
    const auto part = [](float k, float s) {
        const float p = k * s;
        const float low = fmaf(k, s, -p);  // the rounding error of the product
        return (p - rintf(p)) + low;
    };
    const float cycles = part(k0[m], s0) + part(k1[m], s1) + part(k2[m], s2);
    float s, c;
    sincospif(2.0f * cycles, &s, &c);
    const float a = w ? w[m] : 1.0f;
    out[m] = {a * c, a * s};
}

// (a, b) -> (a + b, a - b)
__global__ void sum_and_difference(C* a, C* b, std::size_t count) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const C x = a[i], y = b[i];
    a[i] = x + y;
    b[i] = x - y;
}

struct Axes {
    int p0, p1, p2;
    const C *t0, *t1, *t2;     // half circles
    const int *r0, *r1, *r2;   // position of each frequency
};

// out = in h^s on each axis, and half of the plane at lag 0 on axis 0.
__global__ void modulate(const C* in, C* out, Axes a, int s0, int s1, int s2) {
    const std::size_t at = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= std::size_t(a.p0) * a.p1 * a.p2) return;
    const int i2 = at % a.p2, i1 = at / a.p2 % a.p1, i0 = at / a.p2 / a.p1;
    C v = in[at];
    if (s0) v = mul(v, a.t0[i0]);
    if (s1) v = mul(v, a.t1[i1]);
    if (s2) v = mul(v, a.t2[i2]);
    out[at] = (i0 == 0 ? 0.5f : 1.0f) * v;
}

__global__ void store_kernel(const C* in, float* kernel, Axes a, int s0, int s1, int s2,
                             float scale) {
    const std::size_t at = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= std::size_t(a.p0) * a.p1 * a.p2) return;
    const int i2 = at % a.p2, i1 = at / a.p2 % a.p1, i0 = at / a.p2 / a.p1;
    const int q0 = s0 * a.p0 + a.r0[i0], q1 = s1 * a.p1 + a.r1[i1], q2 = s2 * a.p2 + a.r2[i2];
    kernel[(std::size_t(q0) * 2 * a.p1 + q1) * 2 * a.p2 + q2] = scale * in[at].x;
}

// The same for a spectrum on the whole padded grid, in the normal order of frequencies.
__global__ void reorder_kernel(const float* spectrum, float* kernel, Axes a) {
    const std::size_t at = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int m0 = a.p0 == 1 ? 1 : 2 * a.p0, m1 = 2 * a.p1, m2 = 2 * a.p2;
    if (at >= std::size_t(m0) * m1 * m2) return;
    const int f2 = at % m2, f1 = at / m2 % m1, f0 = at / m2 / m1;
    const int q0 = f0 % 2 * a.p0 + a.r0[f0 / 2], q1 = f1 % 2 * a.p1 + a.r1[f1 / 2],
              q2 = f2 % 2 * a.p2 + a.r2[f2 / 2];
    kernel[(std::size_t(q0) * m1 + q1) * m2 + q2] = spectrum[at];
}

void check_fft(cufftResult r, const char* what) {
    if (r != CUFFT_SUCCESS) throw std::runtime_error(std::string(what) + ": cuFFT error");
}

int blocks_for(std::size_t count) { return int((count + kThreads - 1) / kThreads); }

}  // namespace

const std::vector<int>& supported_lengths() {
    static const std::vector<int> lengths = {
#define KLENS_LENGTH(n, a, b, c) n,
        KLENS_PLANS(KLENS_LENGTH)
#undef KLENS_LENGTH
    };
    return lengths;
}

int supported_length(int n) {
    const auto& all = supported_lengths();
    const auto it = std::lower_bound(all.begin(), all.end(), n);
    if (n < 1 || it == all.end()) throw std::invalid_argument("image axis out of range");
    return *it;
}

NormalOp::NormalOp(Shape n) : n_(n) {
    for (int a = 0; a < 3; ++a) {
        p_[a] = a == 0 && n[0] == 1 ? 1 : supported_length(n[a]);
        twiddle_[a] = gpu::Buffer<cufftComplex>(half_circle(p_[a]));
        const std::vector<int> frequency = digit_order(p_[a]);
        std::vector<int> inverse(p_[a]);
        for (int p = 0; p < p_[a]; ++p) inverse[frequency[p]] = p;
        position_[a] = gpu::Buffer<int>(inverse);
    }
    // set_kernel() and apply() make the other buffers, so that they do not add to the peak memory of
    // the set-up.
    if (n_[0] == 1) return;

    // Steps 2 to 4 use planes_ x (n1 n2 + 2 P1 n2) values. Keep them in a third of the L2 cache.
    int device = 0;
    cudaDeviceProp prop{};
    gpu::check(cudaGetDevice(&device), "device");
    gpu::check(cudaGetDeviceProperties(&prop, device), "device");
    const std::size_t plane_bytes = (std::size_t(n_[1]) + 2 * p_[1]) * n_[2] * sizeof(C);
    planes_ = int(std::clamp<std::size_t>(prop.l2CacheSize / 3 / plane_bytes, 1, 2 * p_[0]));
}

Shape NormalOp::padded() const { return {p_[0] == 1 ? 1 : 2 * p_[0], 2 * p_[1], 2 * p_[2]}; }

void NormalOp::set_kernel(const float* spectrum) {
    const Axes axes{p_[0], p_[1], p_[2], twiddle_[0].get(), twiddle_[1].get(), twiddle_[2].get(),
                    position_[0].get(), position_[1].get(), position_[2].get()};
    if (kernel_.size() == 0) kernel_ = gpu::Buffer<float>(voxels(padded()));
    reorder_kernel<<<blocks_for(kernel_.size()), kThreads>>>(spectrum, kernel_.get(), axes);
    gpu::check(cudaGetLastError(), "launch");
}

NormalOp::NormalOp(Shape n, Trajectory k, const float* weights, double tolerance) : NormalOp(n) {
    const int halves = p_[0] == 1 ? 1 : 2;  // of the frequencies on axis 0
    if (k.count > std::size_t(1) << 30) throw std::invalid_argument("more than 2^30 samples");
    const Axes axes{p_[0], p_[1], p_[2], twiddle_[0].get(), twiddle_[1].get(), twiddle_[2].get(),
                    position_[0].get(), position_[1].get(), position_[2].get()};
    const std::size_t count = voxels(p_);

    // The point spread function T[l] = sum of w exp(+j 2 pi k . l) at the lags l. T[-l] is
    // conj(T[l]), so the lags with l0 >= 0 are enough. They are four blocks of P voxels:
    // l1 and l2 each in [0, P) or in [P, 2P), and the second range stands for [-P, 0).
    std::array<gpu::Buffer<cufftComplex>, 4> block;
    {
        Nufft nufft(p_, k, tolerance, tolerance < Nufft::smallest_tolerance(1.25) ? 2.0 : 1.25);
        gpu::Buffer<cufftComplex> strengths(k.count);
        for (int o = 0; o < 4; ++o) {
            const int lag1 = o / 2 ? -p_[1] : 0, lag2 = o % 2 ? -p_[2] : 0;
            shift_strengths<<<blocks_for(k.count), kThreads>>>(
                k.k0, k.k1, k.k2, weights, int(k.count), float(p_[0] / 2),
                float(p_[1] / 2 + lag1), float(p_[2] / 2 + lag2), strengths.get());
            gpu::check(cudaGetLastError(), "launch");
            block[o] = gpu::Buffer<cufftComplex>(count);
            nufft.type1(strengths.get(), block[o].get());
        }
    }
    // Frequency 2q + s: the second range has the factor exp(-j pi (2q + s)) = (-1)^s.
    const auto butterfly = [&](int a, int b) {
        sum_and_difference<<<blocks_for(count), kThreads>>>(block[a].get(), block[b].get(), count);
        gpu::check(cudaGetLastError(), "launch");
    };
    butterfly(0, 1);
    butterfly(2, 3);
    butterfly(0, 2);
    butterfly(1, 3);

    kernel_ = gpu::Buffer<float>(voxels(padded()));
    gpu::Buffer<cufftComplex> work(count);
    cufftHandle plan;
    check_fft(cufftPlan3d(&plan, p_[0], p_[1], p_[2], CUFFT_C2C), "kernel plan");
    // 2 for the other half of the lags, and the scale of the inverse FFT in apply().
    const float scale = float(2.0 / (4.0 * halves * double(count)));
    for (int s = 0; s < 4 * halves; ++s) {
        const int s0 = s / 4, s1 = s / 2 % 2, s2 = s % 2;
        modulate<<<blocks_for(count), kThreads>>>(block[s % 4].get(), work.get(), axes, s0, s1, s2);
        check_fft(cufftExecC2C(plan, work.get(), work.get(), CUFFT_FORWARD), "kernel FFT");
        store_kernel<<<blocks_for(count), kThreads>>>(work.get(), kernel_.get(), axes, s0, s1, s2,
                                                       scale);
        gpu::check(cudaGetLastError(), "launch");
    }
    gpu::check(cudaDeviceSynchronize(), "kernel set-up");
    cufftDestroy(plan);
}

void NormalOp::apply(const cufftComplex* x, const cufftComplex* maps, int coils, cufftComplex* y) {
    if (coils < 1 || (!maps && coils != 1)) throw std::invalid_argument("coils without maps");
    if (kernel_.size() == 0) throw std::logic_error("NormalOp has no kernel");
    const auto [n0, n1, n2] = n_;
    const int area = n1 * n2, total = 2 * p_[0];
    const C *t0 = twiddle_[0].get(), *t1 = twiddle_[1].get(), *t2 = twiddle_[2].get();
    if (n0 == 1) {
        if (work_.size() < std::size_t(coils) * area) {
            work_ = gpu::Buffer<cufftComplex>(std::size_t(coils) * area);
            plane_ = gpu::Buffer<cufftComplex>(std::size_t(coils) * 2 * p_[1] * n2);
        }
        times_maps<<<blocks_for(std::size_t(coils) * area), kThreads>>>(x, maps, area, coils,
                                                                        work_.get());
        run_forward(p_[1], work_.get(), nullptr, plane_.get(), coils, n1, n2, t1);
        run_convolve(p_[2], plane_.get(), kernel_.get(), n2, coils * 2 * p_[1], 2 * p_[1], t2);
        run_inverse(p_[1], plane_.get(), nullptr, work_.get(), false, coils, n1, n2, t1);
        combine_coils<<<blocks_for(area), kThreads>>>(work_.get(), maps, area, coils, y);
        gpu::check(cudaGetLastError(), "launch");
        return;
    }
    if (work_.size() == 0) {
        work_ = gpu::Buffer<cufftComplex>(std::size_t(total) * area);
        plane_ = gpu::Buffer<cufftComplex>(std::size_t(planes_) * 2 * p_[1] * n2);
    }
    gpu::check(cudaMemsetAsync(y, 0, voxels(n_) * sizeof(C)), "memset");
    for (int coil = 0; coil < coils; ++coil) {
        const C* map = maps ? maps + coil * voxels(n_) : nullptr;
        run_forward(p_[0], x, map, work_.get(), 1, n0, area, t0);
        for (int q = 0; q < total; q += planes_) {
            const int planes = std::min(planes_, total - q);
            C* group = work_.get() + std::size_t(q) * area;
            run_forward(p_[1], group, nullptr, plane_.get(), planes, n1, n2, t1);
            run_convolve(p_[2], plane_.get(),
                         kernel_.get() + std::size_t(q) * 2 * p_[1] * 2 * p_[2], n2,
                         planes * 2 * p_[1], planes * 2 * p_[1], t2);
            run_inverse(p_[1], plane_.get(), nullptr, group, false, planes, n1, n2, t1);
        }
        run_inverse(p_[0], work_.get(), map, y, true, 1, n0, area, t0);
    }
}

}  // namespace klens
