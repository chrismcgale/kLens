#include "nufft.h"
#include "spread.cuh"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <thrust/binary_search.h>
#include <thrust/device_ptr.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

// Types 1 and 2 by the usual three steps: spread the samples on a finer regular grid with a
// short smooth function, do an FFT, and divide by the Fourier transform of that function.
// The function is the "exponential of semicircle" of FINUFFT (Barnett, Magland, af Klinteberg,
// SIAM J. Sci. Comput. 2019):  es(z) = exp(beta (sqrt(1 - z^2) - 1)),  |z| <= 1.

namespace klens {
namespace {

using C = cufftComplex;
using namespace spreading;
constexpr int kThreads = 256;
constexpr int kBatch = 32;         // points whose weights are in shared memory at one time
constexpr int kMaxPoints = 1024;   // points in one subproblem (one block)

__device__ __forceinline__ int bin_of(float cells, int n) { return (int(floorf(cells)) + n / 2) / kBin; }

__global__ void find_bins(const float* k0, const float* k1, const float* k2, int count, Grid g,
                          int b1, int b2, unsigned* bin) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= count) return;
    const int c0 = bin_of(fold(k0[m], g.n[0]), g.n[0]), c1 = bin_of(fold(k1[m], g.n[1]), g.n[1]),
              c2 = bin_of(fold(k2[m], g.n[2]), g.n[2]);
    bin[m] = (c0 * b1 + c1) * b2 + c2;
}

__global__ void sort_points(const float* k0, const float* k1, const float* k2, const int* order,
                            int count, Grid g, float3* out) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= count) return;
    const int s = order[m];
    out[m] = {fold(k0[s], g.n[0]), fold(k1[s], g.n[1]), fold(k2[s], g.n[2])};
}

// Type 2: one thread reads the footprint of one point. Sorted points read nearby cells.
template <int W>
__global__ void interpolate(const float3* points, const int* order, int count, Grid g,
                            const C* grid, C* samples) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= count) return;
    float w0[W], w1[W], w2[W];
    const float3 p = points[m];
    const int f0 = weights<W>(g, p.x, w0), f1 = weights<W>(g, p.y, w1), f2 = weights<W>(g, p.z, w2);
    float re = 0, im = 0;
    for (int a = 0; a < W; ++a) {
        const int i0 = wrap(f0 + a, g.n[0]);
        for (int b = 0; b < W; ++b) {
            const C* row = grid + (std::size_t(i0) * g.n[1] + wrap(f1 + b, g.n[1])) * g.n[2];
            float r = 0, i = 0;
            for (int c = 0; c < W; ++c) {
                const C v = row[wrap(f2 + c, g.n[2])];
                r = fmaf(w2[c], v.x, r);
                i = fmaf(w2[c], v.y, i);
            }
            re = fmaf(w0[a] * w1[b], r, re);
            im = fmaf(w0[a] * w1[b], i, im);
        }
    }
    samples[order[m]] = {re, im};
}

struct Size {  // std::array has no device functions
    int n[3];
};

struct Subproblem {
    int bin, first, count;
};

// Type 1: one block spreads the points of one bin on a local grid in shared memory, then adds
// that grid to the fine grid.
//
// No atomics are necessary in the local grid. A footprint covers w consecutive cells on each
// axis, so it has exactly one cell for each residue modulo w. Each thread owns one residue on
// axes 0 and 1 and a few on axis 2, and it writes only to cells with those residues. Two threads
// never write to the same cell, for any number of points.
template <int W>
__global__ void spread(const float3* points, const int* order, const Subproblem* subproblems,
                       int b1, int b2, Grid g, const C* samples, C* grid) {
    extern __shared__ C local[];  // side^3 cells, then the weights
    constexpr int w = W, side = kBin + w + 1, cells = side * side * side;
    float* const table = reinterpret_cast<float*>(local + cells);  // kBatch x 3 x w
    C* const strength = reinterpret_cast<C*>(table + kBatch * 3 * w);
    int* const start = reinterpret_cast<int*>(strength + kBatch);  // kBatch x 3
    const Subproblem s = subproblems[blockIdx.x];
    const int pad = (w + 1) / 2;
    const int low[3] = {s.bin / b2 / b1 * kBin - g.n[0] / 2 - pad,
                        s.bin / b2 % b1 * kBin - g.n[1] / 2 - pad,
                        s.bin % b2 * kBin - g.n[2] / 2 - pad};
    const int t = threadIdx.x;
    for (int i = t; i < cells; i += blockDim.x) local[i] = {0, 0};
    const int own0 = t / w % w, own1 = t % w, own2 = t / (w * w), step2 = blockDim.x / (w * w);

    for (int from = 0; from < s.count; from += kBatch) {
        const int here = min(kBatch, s.count - from);
        __syncthreads();
        for (int i = t; i < 3 * here; i += blockDim.x) {
            const int j = i / 3, axis = i % 3, m = s.first + from + j;
            const float3 p = points[m];
            float v[W];
            start[i] = weights<W>(g, axis == 0 ? p.x : axis == 1 ? p.y : p.z, v) - low[axis];
            for (int c = 0; c < w; ++c) table[i * w + c] = v[c];
            if (axis == 0) strength[j] = samples[order[m]];
        }
        __syncthreads();
        for (int j = 0; j < here; ++j) {
            const float* v = table + 3 * j * w;
            const auto offset = [&](int own, int first) {  // of the owned cell in the footprint
                const int d = own - first % w;
                return d < 0 ? d + w : d;
            };
            const int a = offset(own0, start[3 * j]), b = offset(own1, start[3 * j + 1]);
            const int f2 = start[3 * j + 2];
            const float ab = v[a] * v[w + b];
            const C q = {ab * strength[j].x, ab * strength[j].y};
            C* row = local + ((start[3 * j] + a) * side + start[3 * j + 1] + b) * side;
            for (int o = own2; o < w; o += step2) {
                const int c = offset(o, f2);
                C& cell = row[f2 + c];
                cell.x = fmaf(v[2 * w + c], q.x, cell.x);
                cell.y = fmaf(v[2 * w + c], q.y, cell.y);
            }
        }
    }
    __syncthreads();
    for (int i = t; i < cells; i += blockDim.x) {
        const C v = local[i];
        if (v.x == 0 && v.y == 0) continue;
        const int i0 = wrap(low[0] + i / side / side, g.n[0]),
                  i1 = wrap(low[1] + i / side % side, g.n[1]), i2 = wrap(low[2] + i % side, g.n[2]);
        C* cell = grid + (std::size_t(i0) * g.n[1] + i1) * g.n[2] + i2;
        atomicAdd(&cell->x, v.x);
        atomicAdd(&cell->y, v.y);
    }
}

// Between the image (r = i - n / 2) and the fine grid, with the correction c0 c1 c2.
template <bool kToGrid>
__global__ void correct(C* image, C* grid, Size size, Grid g, const float* c0, const float* c1,
                        const float* c2) {
    const int* n = size.n;
    const std::size_t at = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= std::size_t(n[0]) * n[1] * n[2]) return;
    const int i2 = at % n[2], i1 = at / n[2] % n[1], i0 = at / n[2] / n[1];
    const int j0 = wrap(i0 - n[0] / 2, g.n[0]), j1 = wrap(i1 - n[1] / 2, g.n[1]),
              j2 = wrap(i2 - n[2] / 2, g.n[2]);
    C& cell = grid[(std::size_t(j0) * g.n[1] + j1) * g.n[2] + j2];
    const float c = c0[i0] * c1[i1] * c2[i2];
    if constexpr (kToGrid) cell = {c * image[at].x, c * image[at].y};
    else image[at] = {c * cell.x, c * cell.y};
}

int blocks_for(std::size_t count) { return int((count + kThreads - 1) / kThreads); }

}  // namespace

struct Nufft::Impl {
    Shape n;
    Size size;
    Grid g{};
    int count, b1, b2;
    gpu::Buffer<float3> points;
    gpu::Buffer<int> order;
    gpu::Buffer<Subproblem> subproblems;
    std::array<gpu::Buffer<float>, 3> correct;
    gpu::Buffer<C> grid;
    cufftHandle plan = 0;
    ~Impl() {
        if (plan) cufftDestroy(plan);
    }
    void fft(int direction) {
        if (cufftExecC2C(plan, grid.get(), grid.get(), direction) != CUFFT_SUCCESS)
            throw std::runtime_error("cuFFT failed");
    }
};

Nufft::Nufft(Shape n, Trajectory k, double tolerance, double upsampling)
    : impl_(std::make_unique<Impl>()) {
    if (upsampling != 1.25 && upsampling != 2.0)
        throw std::invalid_argument("the upsampling must be 1.25 or 2");
    if (!(tolerance > 0) || k.count > std::size_t(1) << 30 || std::min({n[0], n[1], n[2]}) < 1)
        throw std::invalid_argument("bad NUFFT size or tolerance");
    Impl& p = *impl_;
    p.n = n;
    p.size = {{n[0], n[1], n[2]}};
    p.count = int(k.count);
    const double beta = set_function(p.g, tolerance, upsampling);
    int bins[3];
    for (int a = 0; a < 3; ++a) {
        p.g.n[a] = fine_length(n[a], upsampling, p.g.w);
        bins[a] = (p.g.n[a] + kBin - 1) / kBin;
        p.correct[a] = gpu::Buffer<float>(correction(n[a], p.g.n[a], p.g.w, beta));
    }
    p.b1 = bins[1];
    p.b2 = bins[2];

    if (p.count > 0) {
        const int all = bins[0] * bins[1] * bins[2];
        gpu::Buffer<int> starts(all + 1);
        p.order = gpu::Buffer<int>(p.count);
        {
            gpu::Buffer<unsigned> bin(p.count);
            find_bins<<<blocks_for(p.count), kThreads>>>(k.k0, k.k1, k.k2, p.count, p.g, p.b1, p.b2,
                                                         bin.get());
            gpu::check(cudaGetLastError(), "launch");
            const thrust::device_ptr<unsigned> keys(bin.get());
            const thrust::device_ptr<int> order(p.order.get()), first(starts.get());
            thrust::sequence(order, order + p.count);
            thrust::sort_by_key(keys, keys + p.count, order);
            thrust::lower_bound(keys, keys + p.count, thrust::counting_iterator<unsigned>(0),
                                thrust::counting_iterator<unsigned>(all + 1), first);
        }
        p.points = gpu::Buffer<float3>(p.count);
        sort_points<<<blocks_for(p.count), kThreads>>>(k.k0, k.k1, k.k2, p.order.get(), p.count,
                                                       p.g, p.points.get());
        gpu::check(cudaGetLastError(), "launch");
        const std::vector<int> first = starts.read();
        std::vector<Subproblem> subs;
        for (int b = 0; b < all; ++b)
            for (int m = first[b]; m < first[b + 1]; m += kMaxPoints)
                subs.push_back({b, m, std::min(kMaxPoints, first[b + 1] - m)});
        p.subproblems = gpu::Buffer<Subproblem>(subs);
    }
    p.grid = gpu::Buffer<C>(std::size_t(p.g.n[0]) * p.g.n[1] * p.g.n[2]);
    if (cufftPlan3d(&p.plan, p.g.n[0], p.g.n[1], p.g.n[2], CUFFT_C2C) != CUFFT_SUCCESS)
        throw std::runtime_error("cuFFT plan failed");
    gpu::check(cudaDeviceSynchronize(), "NUFFT set-up");
}

Nufft::~Nufft() = default;

void Nufft::type1(const C* samples, C* image) {
    Impl& p = *impl_;
    p.grid.zero();
    if (p.count > 0) {
        const int w = p.g.w, side = kBin + w + 1;
        const int bytes = side * side * side * int(sizeof(C)) +
                          kBatch * int(3 * w * sizeof(float) + sizeof(C) + 3 * sizeof(int));
        const int threads = w * w * std::max(1, std::min(w, 256 / (w * w)));
        with_width(w, [&](auto width) {
            constexpr int W = decltype(width)::value;
            gpu::check(cudaFuncSetAttribute(spread<W>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            bytes), "shared memory");
            spread<W><<<int(p.subproblems.size()), threads, bytes>>>(p.points.get(), p.order.get(),
                p.subproblems.get(), p.b1, p.b2, p.g, samples, p.grid.get());
        });
        gpu::check(cudaGetLastError(), "launch");
    }
    p.fft(CUFFT_INVERSE);  // the sign +j
    correct<false><<<blocks_for(voxels(p.n)), kThreads>>>(image, p.grid.get(), p.size, p.g,
        p.correct[0].get(), p.correct[1].get(), p.correct[2].get());
    gpu::check(cudaGetLastError(), "launch");
}

void Nufft::type2(const C* image, C* samples) {
    Impl& p = *impl_;
    if (p.count == 0) return;
    p.grid.zero();
    correct<true><<<blocks_for(voxels(p.n)), kThreads>>>(const_cast<C*>(image), p.grid.get(), p.size,
        p.g, p.correct[0].get(), p.correct[1].get(), p.correct[2].get());
    p.fft(CUFFT_FORWARD);
    with_width(p.g.w, [&](auto width) {
        interpolate<decltype(width)::value><<<blocks_for(p.count), kThreads>>>(
            p.points.get(), p.order.get(), p.count, p.g, p.grid.get(), samples);
    });
    gpu::check(cudaGetLastError(), "launch");
}

}  // namespace klens
