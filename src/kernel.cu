#include "phasor_sum.h"
#include <algorithm>
#include <chrono>
#include <numbers>
#include <stdexcept>
#include <string>

// Four versions of one kernel, each changing one thing from the version before.
// In all of them, one thread computes one output point n:
//
//   phase = 2 pi (kx[m] x[n] + ky[m] y[n] + kz[m] z[n])
//   re[n] += sum over m of  mu_re[m] cos(phase) - mu_im[m] sin(phase)
//   im[n] += sum over m of  mu_im[m] cos(phase) + mu_re[m] sin(phase)
//
// The parallel loop is over n because each thread then writes only its own output.
// Parallel over m, every thread would add to every output and need atomics.
//
// One launch covers the points [n0, n1) and M samples, and adds to re and im. The host
// splits large problems into several launches.

namespace phasor_sum {
namespace {

constexpr int kBlockSize = 256;
constexpr float kTwoPi = 2.0f * std::numbers::pi_v<float>;
// Bounds the time of one launch: the display watchdog stops a kernel that runs for seconds.
constexpr long long kTermsPerLaunch = 1LL << 30;

#define KERNEL_ARGS                                                                       \
    int n0, int n1, int M, const float *kx, const float *ky, const float *kz,             \
    const float *mu_re, const float *mu_im, const float *x, const float *y,               \
    const float *z, float *re, float *im

// Step 1: the plain loop. Every pass reads and writes re[n] and im[n] in GPU memory,
// because the compiler must assume that the pointers could overlap.
__global__ void sum_step1(KERNEL_ARGS) {
    const int n = n0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= n1) return;  // the range need not be a multiple of the block size
    // The earlier chunks wait aside, so that the running sum in memory stays small.
    const float re_before = re[n], im_before = im[n];
    re[n] = 0;
    im[n] = 0;
    for (int m = 0; m < M; ++m) {
        const float phase = kTwoPi * (kx[m] * x[n] + ky[m] * y[n] + kz[m] * z[n]);
        const float c = cosf(phase), s = sinf(phase);
        re[n] += mu_re[m] * c - mu_im[m] * s;
        im[n] += mu_im[m] * c + mu_re[m] * s;
    }
    re[n] += re_before;
    im[n] += im_before;
}

// Step 2: keep the point and the running sums in registers. Only the sample itself is
// read from memory in each pass.
__global__ void sum_step2(KERNEL_ARGS) {
    const int n = n0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= n1) return;
    const float xn = x[n], yn = y[n], zn = z[n];
    float r = 0, i = 0;
    for (int m = 0; m < M; ++m) {
        const float phase = kTwoPi * (kx[m] * xn + ky[m] * yn + kz[m] * zn);
        const float c = cosf(phase), s = sinf(phase);
        r += mu_re[m] * c - mu_im[m] * s;
        i += mu_im[m] * c + mu_re[m] * s;
    }
    re[n] += r;
    im[n] += i;
}

// Step 3: work in cycles. sincospif(a) returns sin and cos of pi*a in one call, and it
// never multiplies by a rounded pi.
__global__ void sum_step3(KERNEL_ARGS) {
    const int n = n0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= n1) return;
    const float xn = x[n], yn = y[n], zn = z[n];
    float r = 0, i = 0;
    for (int m = 0; m < M; ++m) {
        const float cycles = kx[m] * xn + ky[m] * yn + kz[m] * zn;
        float s, c;
        sincospif(2.0f * cycles, &s, &c);
        r += mu_re[m] * c - mu_im[m] * s;
        i += mu_im[m] * c + mu_re[m] * s;
    }
    re[n] += r;
    im[n] += i;
}

// Step 4: use the GPU's built-in sine and cosine circuits. They are fast but only
// accurate near zero. Whole cycles do not change the answer, so subtract them first
// and the phase stays within [-pi, pi].
__global__ void sum_step4(KERNEL_ARGS) {
    const int n = n0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= n1) return;
    const float xn = x[n], yn = y[n], zn = z[n];
    float r = 0, i = 0;
    for (int m = 0; m < M; ++m) {
        float cycles = kx[m] * xn + ky[m] * yn + kz[m] * zn;
        cycles -= rintf(cycles);
        const float phase = kTwoPi * cycles;
        const float c = __cosf(phase), s = __sinf(phase);
        r += mu_re[m] * c - mu_im[m] * s;
        i += mu_im[m] * c + mu_re[m] * s;
    }
    re[n] += r;
    im[n] += i;
}

using Kernel = void (*)(KERNEL_ARGS);
const Kernel kSteps[kGpuSteps] = {sum_step1, sum_step2, sum_step3, sum_step4};

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct DeviceArray {
    float* ptr = nullptr;
    std::size_t bytes;
    explicit DeviceArray(std::size_t n) : bytes(n * sizeof(float)) {
        check(cudaMalloc(&ptr, bytes), "cudaMalloc");
    }
    explicit DeviceArray(const std::vector<float>& v) : DeviceArray(v.size()) {
        check(cudaMemcpy(ptr, v.data(), bytes, cudaMemcpyHostToDevice), "copy to GPU");
    }
    ~DeviceArray() { cudaFree(ptr); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    void read(std::vector<float>& v) const {
        check(cudaMemcpy(v.data(), ptr, bytes, cudaMemcpyDeviceToHost), "copy from GPU");
    }
};

}  // namespace

Result sum_gpu(const Samples& s, const Points& p, Timing* t, int step) {
    check_inputs(s, p);
    if (step < 1 || step > kGpuSteps) throw std::invalid_argument("no such kernel step");
    // Indices in the kernel are int.
    constexpr std::size_t kMaxCount = 1u << 30;
    if (p.size() > kMaxCount || s.size() > kMaxCount)
        throw std::invalid_argument("more than 2^30 points or samples");
    const Kernel kernel = kSteps[step - 1];
    using clock = std::chrono::steady_clock;
    const auto ms = [](clock::duration d) {
        return std::chrono::duration<double, std::milli>(d).count();
    };
    const int N = int(p.size()), M = int(s.size());
    Result out{std::vector<float>(N), std::vector<float>(N)};
    if (t) *t = {};
    if (N == 0 || M == 0) return out;  // an empty sum is zero

    const auto t0 = clock::now();
    DeviceArray kx(s.kx), ky(s.ky), kz(s.kz), mu_re(s.mu_re), mu_im(s.mu_im);
    DeviceArray x(p.x), y(p.y), z(p.z), re(N), im(N);
    check(cudaMemset(re.ptr, 0, re.bytes), "memset");
    check(cudaMemset(im.ptr, 0, im.bytes), "memset");
    check(cudaDeviceSynchronize(), "setup");

    const int chunk = std::min(M, int(kSampleChunk));
    // At least one block of points per launch.
    const int points = int(std::max<long long>(kTermsPerLaunch / chunk, kBlockSize));

    const auto t1 = clock::now();
    for (int m0 = 0; m0 < M; m0 += chunk) {
        const int count = std::min(chunk, M - m0);
        for (int n0 = 0; n0 < N; n0 += points) {
            const int n1 = std::min(n0 + points, N);
            const int blocks = (n1 - n0 + kBlockSize - 1) / kBlockSize;
            kernel<<<blocks, kBlockSize>>>(n0, n1, count, kx.ptr + m0, ky.ptr + m0, kz.ptr + m0,
                                           mu_re.ptr + m0, mu_im.ptr + m0, x.ptr, y.ptr, z.ptr,
                                           re.ptr, im.ptr);
            check(cudaGetLastError(), "launch");
        }
    }
    check(cudaDeviceSynchronize(), "kernel");  // launches return before the work ends
    const auto t2 = clock::now();

    re.read(out.re);
    im.read(out.im);
    const auto t3 = clock::now();
    if (t) {
        t->kernel_ms = ms(t2 - t1);
        t->total_ms = ms(t3 - t0);
    }
    return out;
}

}  // namespace phasor_sum
