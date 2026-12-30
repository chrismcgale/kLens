#include "nufft.h"
#include <cmath>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

namespace klens {
namespace {

using C = cufftComplex;

// Real part of the inner product, which is all that CG needs for a Hermitian operator. The sum
// is in double: a float sum over 10^7 voxels loses digits.
double dot(const C* a, const C* b, std::size_t n) {
    return thrust::transform_reduce(
        thrust::device, thrust::counting_iterator<std::size_t>(0),
        thrust::counting_iterator<std::size_t>(n),
        [=] __device__(std::size_t i) -> double {
            return double(a[i].x) * b[i].x + double(a[i].y) * b[i].y;
        },
        0.0, thrust::plus<double>());
}

// y = a x + b y
void combine(float a, const C* x, float b, C* y, std::size_t n) {
    thrust::for_each_n(thrust::device, thrust::counting_iterator<std::size_t>(0), n,
                       [=] __device__(std::size_t i) -> void {
                           y[i] = {a * x[i].x + b * y[i].x, a * x[i].y + b * y[i].y};
                       });
}

// Adds the value of every thread to *total. All threads of the block must call it.
__device__ void add_to_total(double value, double* total) {
    for (int step = 16; step > 0; step /= 2) value += __shfl_down_sync(~0u, value, step);
    __shared__ double warps[8];
    if (threadIdx.x % 32 == 0) warps[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x) return;
    double sum = 0;
    for (int w = 0; w < 8; ++w) sum += warps[w];
    atomicAdd(total, sum);
}

// r = p = b - (A + lambda) x, with q = A x.
__global__ void cg_start(const C* b, const C* x, const C* q, float lambda, std::size_t n, C* r, C* p,
                         double* rr) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    double sum = 0;
    if (i < n) {
        const C v = {b[i].x - q[i].x - lambda * x[i].x, b[i].y - q[i].y - lambda * x[i].y};
        r[i] = p[i] = v;
        sum = double(v.x) * v.x + double(v.y) * v.y;
    }
    add_to_total(sum, rr);
}

__global__ void cg_curvature(const C* p, C* q, float lambda, std::size_t n, double* pq) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    double sum = 0;
    if (i < n) {
        q[i] = {q[i].x + lambda * p[i].x, q[i].y + lambda * p[i].y};
        sum = double(p[i].x) * q[i].x + double(p[i].y) * q[i].y;
    }
    add_to_total(sum, pq);
}

// A step of 0 when the residual is 0 or the curvature is not positive (the rounding limit).
__global__ void cg_step(const C* p, const C* q, std::size_t n, const double* rr, const double* pq,
                        C* x, C* r, double* next) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const float a = *pq > 0 ? float(*rr / *pq) : 0.0f;
    double sum = 0;
    if (i < n) {
        x[i] = {x[i].x + a * p[i].x, x[i].y + a * p[i].y};
        r[i] = {r[i].x - a * q[i].x, r[i].y - a * q[i].y};
        sum = double(r[i].x) * r[i].x + double(r[i].y) * r[i].y;
    }
    add_to_total(sum, next);
}

__global__ void cg_direction(const C* r, std::size_t n, const double* rr, const double* next, C* p) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float b = *rr > 0 ? float(*next / *rr) : 0.0f;
    p[i] = {r[i].x + b * p[i].x, r[i].y + b * p[i].y};
}

}  // namespace

std::vector<double> conjugate_gradient(const Operator& apply, std::size_t n, const C* b,
                                       float lambda, int iterations, C* x) {
    gpu::Buffer<C> r(n), p(n), q(n);
    gpu::check(cudaMemset(x, 0, n * sizeof(C)), "memset");
    gpu::check(cudaMemcpy(r.get(), b, n * sizeof(C), cudaMemcpyDeviceToDevice), "copy");
    gpu::check(cudaMemcpy(p.get(), b, n * sizeof(C), cudaMemcpyDeviceToDevice), "copy");
    const double start = dot(b, b, n);
    std::vector<double> residual;
    double rr = start;
    for (int i = 0; i < iterations && rr > 0; ++i) {
        apply(p.get(), q.get());
        if (lambda != 0) combine(lambda, p.get(), 1.0f, q.get(), n);
        const double pq = dot(p.get(), q.get(), n);
        if (!(pq > 0)) break;  // the operator is positive, so this is the rounding limit
        const float alpha = float(rr / pq);
        combine(alpha, p.get(), 1.0f, x, n);
        combine(-alpha, q.get(), 1.0f, r.get(), n);
        const double next = dot(r.get(), r.get(), n);
        combine(1.0f, r.get(), float(next / rr), p.get(), n);
        rr = next;
        residual.push_back(std::sqrt(rr / start));
    }
    return residual;
}

WarmStartCg::WarmStartCg(std::size_t voxels, int max_iterations)
    : n_(voxels), max_(max_iterations), r_(voxels), p_(voxels), q_(voxels),
      rr_(max_iterations + 1), pq_(max_iterations + 1) {}

void WarmStartCg::solve(const Operator& apply, const C* b, float lambda, int iterations, C* x) {
    if (iterations < 0 || iterations > max_) throw std::invalid_argument("too many CG iterations");
    const int blocks = int((n_ + 255) / 256);
    const std::size_t scalars = rr_.size() * sizeof(double);
    gpu::check(cudaMemsetAsync(rr_.get(), 0, scalars), "memset");
    gpu::check(cudaMemsetAsync(pq_.get(), 0, scalars), "memset");
    apply(x, q_.get());
    cg_start<<<blocks, 256>>>(b, x, q_.get(), lambda, n_, r_.get(), p_.get(), rr_.get());
    for (int i = 0; i < iterations; ++i) {
        double *rr = rr_.get() + i, *pq = pq_.get() + i;
        apply(p_.get(), q_.get());
        cg_curvature<<<blocks, 256>>>(p_.get(), q_.get(), lambda, n_, pq);
        cg_step<<<blocks, 256>>>(p_.get(), q_.get(), n_, rr, pq, x, r_.get(), rr + 1);
        if (i + 1 < iterations) cg_direction<<<blocks, 256>>>(r_.get(), n_, rr, rr + 1, p_.get());
    }
    gpu::check(cudaGetLastError(), "launch");
}

}  // namespace klens
