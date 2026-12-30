#pragma once
// Non-uniform FFT and the normal operator of non-Cartesian MRI, on the GPU, single precision.
//
// The image has n[0] x n[1] x n[2] voxels and n[2] is contiguous in memory. Voxel index i on an
// axis has the coordinate r = i - floor(n / 2). The trajectory k is in cycles per voxel, in
// [-0.5, 0.5]. With d for the samples and f for the image:
//
//   type 2, forward A:    d_m = sum over r of f_r exp(-j 2 pi k_m . r)
//   type 1, adjoint A^H:  f_r = sum over m of d_m exp(+j 2 pi k_m . r)
//
// The type 1 sign is the sign of the direct sum in klens.h. All pointers are to memory on the card.
#include "gpu_util.h"
#include <array>
#include <cufft.h>
#include <functional>
#include <memory>

namespace klens {

using Shape = std::array<int, 3>;
inline std::size_t voxels(Shape n) { return std::size_t(n[0]) * n[1] * n[2]; }

struct Trajectory {  // coordinates on the card; kx goes with axis 0
    const float *k0, *k1, *k2;
    std::size_t count;
};

class Nufft {
public:
    static double smallest_tolerance(double upsampling) { return upsampling == 2.0 ? 1e-5 : 1e-4; }

    // `tolerance` is the wanted relative L2 error. `upsampling` is 1.25 or 2: 1.25 needs a quarter
    // of the memory, but it cannot go below 1e-4 in single precision.
    // The plan keeps its own sorted copy of the trajectory.
    Nufft(Shape n, Trajectory k, double tolerance, double upsampling = 1.25);
    ~Nufft();
    void type1(const cufftComplex* samples, cufftComplex* image);
    void type2(const cufftComplex* image, cufftComplex* samples);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// y = sum over coils c of  conj(S_c) A^H W A (S_c x)
//
// A^H W A is a convolution with a fixed kernel (Toeplitz). The usual method pads each axis to
// twice its length. This class never stores the padded grid: see normal_op.cu.
class NormalOp {
public:
    // Below 1e-4 the set-up uses the upsampling 2 and needs more memory.
    // `weights` has one real weight for each sample, or null for 1.
    NormalOp(Shape n, Trajectory k, const float* weights, double tolerance);
    // Without a kernel: call set_kernel before apply.
    explicit NormalOp(Shape n);
    // `spectrum` is the FFT of the point spread function on the padded grid, with lag 0 at index 0:
    // padded()[0] x padded()[1] x padded()[2] real values, divided by their number.
    void set_kernel(const float* spectrum);
    Shape padded() const;
    // `maps` has coils x voxels values, or null for one coil with S = 1. y must not overlap x.
    void apply(const cufftComplex* x, const cufftComplex* maps, int coils, cufftComplex* y);
    Shape shape() const { return n_; }

private:
    Shape n_, p_;                 // image size, and the FFT length on each axis
    int planes_;                  // planes in one pass over axes 1 and 2
    gpu::Buffer<float> kernel_;   // 8 p0 p1 p2 real values, digit-reversed on each axis
    gpu::Buffer<cufftComplex> work_, plane_;
    std::array<gpu::Buffer<cufftComplex>, 3> twiddle_;
    std::array<gpu::Buffer<int>, 3> position_;  // digit-reversed position of each frequency
};

// The smallest FFT length >= n that NormalOp supports. Throws above the largest one.
int supported_length(int n);
const std::vector<int>& supported_lengths();

// CG for (A + lambda) x = b from x = 0, where apply(x, y) sets y = A x and A is Hermitian and
// positive. Returns |r| / |b| after each step.
using Operator = std::function<void(const cufftComplex* x, cufftComplex* y)>;
std::vector<double> conjugate_gradient(const Operator& apply, std::size_t voxels,
                                       const cufftComplex* b, float lambda, int iterations,
                                       cufftComplex* x);

// CG from the image in x, with a fixed number of steps. The scalars stay on the card, so the host
// never waits: solve() returns before the work is done.
class WarmStartCg {
public:
    explicit WarmStartCg(std::size_t voxels, int max_iterations);
    void solve(const Operator& apply, const cufftComplex* b, float lambda, int iterations,
               cufftComplex* x);

private:
    std::size_t n_;
    int max_;
    gpu::Buffer<cufftComplex> r_, p_, q_;
    gpu::Buffer<double> rr_, pq_;  // one value for each iteration
};

}  // namespace klens
