#pragma once
// Kernels for the coil maps and the sample weights, shared by the baselines.
#include <cufft.h>

namespace {

using C = cufftComplex;

inline int blocks_for(std::size_t n) { return int((n + 255) / 256); }

// out[c] = x S_c for a batch of coils.
__global__ void times_map(const C* x, const C* map, std::size_t n, int coils, C* out) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * coils) return;
    const C a = x[i % n], s = map[i];
    out[i] = {a.x * s.x - a.y * s.y, a.x * s.y + a.y * s.x};
}

__global__ void add_conj_map(const C* v, const C* map, std::size_t n, int coils, C* y) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    C sum = y[i];
    for (int c = 0; c < coils; ++c) {
        const C a = v[c * n + i], s = map[c * n + i];
        sum.x += a.x * s.x + a.y * s.y;
        sum.y += a.y * s.x - a.x * s.y;
    }
    y[i] = sum;
}

__global__ void times_real(C* d, const float* w, std::size_t n, int batch) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * batch) return;
    const float a = w[i % n];
    d[i].x *= a;
    d[i].y *= a;
}

}  // namespace
