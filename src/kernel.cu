#include "fhd.h"
#include <chrono>
#include <stdexcept>
#include <string>

// Four versions of one kernel, each changing one thing from the version before.
// In all of them, one thread computes one output point n:
//
//   phase = 2 pi (kx[m] x[n] + ky[m] y[n] + kz[m] z[n])
//   rF[n] = sum over m of  rMu[m] cos(phase) - iMu[m] sin(phase)
//   iF[n] = sum over m of  iMu[m] cos(phase) + rMu[m] sin(phase)
//
// The parallel loop is over n because each thread then writes only its own output.
// Parallel over m, every thread would add to every output and need atomics.

constexpr int kBlockSize = 256;
constexpr float kTwoPi = 6.2831853f;

#define KERNEL_ARGS                                                              \
    int N, int M, const float *kx, const float *ky, const float *kz,             \
    const float *rMu, const float *iMu, const float *x, const float *y,          \
    const float *z, float *rF, float *iF

// Step 1: the CPU loop, unchanged. Every pass reads and writes rF[n] and iF[n] in
// GPU memory, because the compiler must assume the pointers could overlap.
__global__ void fhd_step1(KERNEL_ARGS) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;  // N need not be a multiple of the block size
    rF[n] = 0;
    iF[n] = 0;
    for (int m = 0; m < M; ++m) {
        const float phase = kTwoPi * (kx[m] * x[n] + ky[m] * y[n] + kz[m] * z[n]);
        const float c = cosf(phase), s = sinf(phase);
        rF[n] += rMu[m] * c - iMu[m] * s;
        iF[n] += iMu[m] * c + rMu[m] * s;
    }
}

// Step 2: keep the point and the running sums in registers. Memory accesses per pass
// drop from 14 to 5: only the sample itself is read.
__global__ void fhd_step2(KERNEL_ARGS) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float xn = x[n], yn = y[n], zn = z[n];
    float r = 0, i = 0;
    for (int m = 0; m < M; ++m) {
        const float phase = kTwoPi * (kx[m] * xn + ky[m] * yn + kz[m] * zn);
        const float c = cosf(phase), s = sinf(phase);
        r += rMu[m] * c - iMu[m] * s;
        i += iMu[m] * c + rMu[m] * s;
    }
    rF[n] = r;
    iF[n] = i;
}

// Step 3: work in cycles. sincospif(a) returns sin and cos of pi*a in one call. It
// never multiplies by a rounded pi, so large phases should cost less and lose less.
__global__ void fhd_step3(KERNEL_ARGS) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float xn = x[n], yn = y[n], zn = z[n];
    float r = 0, i = 0;
    for (int m = 0; m < M; ++m) {
        const float cycles = kx[m] * xn + ky[m] * yn + kz[m] * zn;
        float s, c;
        sincospif(2.0f * cycles, &s, &c);
        r += rMu[m] * c - iMu[m] * s;
        i += iMu[m] * c + rMu[m] * s;
    }
    rF[n] = r;
    iF[n] = i;
}

// Step 4: use the GPU's built-in sine and cosine circuits. They are fast but only
// accurate near zero. Whole cycles do not change the answer, so subtract them first
// and the phase stays within [-pi, pi].
__global__ void fhd_step4(KERNEL_ARGS) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float xn = x[n], yn = y[n], zn = z[n];
    float r = 0, i = 0;
    for (int m = 0; m < M; ++m) {
        float cycles = kx[m] * xn + ky[m] * yn + kz[m] * zn;
        cycles -= rintf(cycles);
        const float phase = kTwoPi * cycles;
        const float c = __cosf(phase), s = __sinf(phase);
        r += rMu[m] * c - iMu[m] * s;
        i += iMu[m] * c + rMu[m] * s;
    }
    rF[n] = r;
    iF[n] = i;
}

using Kernel = void (*)(KERNEL_ARGS);
static const Kernel kSteps[kGpuSteps] = {fhd_step1, fhd_step2, fhd_step3, fhd_step4};

// ---------------------------------------------------------------- host side

static void check(cudaError_t e, const char* what) {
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

Result fhd_gpu(const Samples& s, const Points& p, Timing* t, int step) {
    if (step < 1 || step > kGpuSteps) throw std::invalid_argument("no such kernel step");
    const Kernel kernel = kSteps[step - 1];
    using clock = std::chrono::steady_clock;
    const auto ms = [](clock::duration d) {
        return std::chrono::duration<double, std::milli>(d).count();
    };
    const int N = int(p.size()), M = int(s.size());
    Result out{std::vector<float>(N), std::vector<float>(N)};

    const auto t0 = clock::now();
    DeviceArray kx(s.kx), ky(s.ky), kz(s.kz), rMu(s.rMu), iMu(s.iMu);
    DeviceArray x(p.x), y(p.y), z(p.z), rF(N), iF(N);
    // All bits set is NaN, so a point the kernel never writes fails the tests.
    check(cudaMemset(rF.ptr, 0xFF, rF.bytes), "memset");
    check(cudaMemset(iF.ptr, 0xFF, iF.bytes), "memset");
    check(cudaDeviceSynchronize(), "setup");

    const auto t1 = clock::now();
    const int blocks = (N + kBlockSize - 1) / kBlockSize;
    kernel<<<blocks, kBlockSize>>>(N, M, kx.ptr, ky.ptr, kz.ptr, rMu.ptr, iMu.ptr,
                                   x.ptr, y.ptr, z.ptr, rF.ptr, iF.ptr);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "kernel");  // launches return before the work ends
    const auto t2 = clock::now();

    rF.read(out.r);
    iF.read(out.i);
    const auto t3 = clock::now();
    if (t) {
        t->kernel_ms = ms(t2 - t1);
        t->total_ms = ms(t3 - t0);
    }
    return out;
}
