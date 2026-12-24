#pragma once
#include <cstddef>
#include <vector>

// F(x_n) = sum over m of mu_m * exp(+j 2 pi k_m . x_n)
//
// MRI:          k_m in cycles/m, x_n in m, mu_m = conj(phi_m) * d_m
// Beamforming:  k_m = -p_m / lambda, x_n = unit look direction, mu_m = taper_m * s_m
// k . x is in cycles in both cases.

struct Samples {  // M inputs
    std::vector<float> kx, ky, kz, rMu, iMu;
    std::size_t size() const { return kx.size(); }
};

struct Points {  // N places to evaluate the sum
    std::vector<float> x, y, z;
    std::size_t size() const { return x.size(); }
};

struct Result {  // N outputs
    std::vector<float> r, i;
};

struct Timing {
    double kernel_ms = 0;  // the sum alone
    double total_ms = 0;   // GPU: also the copies to and from the card
};

// Double precision, one thread. Slow; the tests compare against it.
Result fhd_reference(const Samples& s, const Points& p);

// Single precision, all cores, vectorised. The baseline for any speedup.
Result fhd_cpu(const Samples& s, const Points& p, Timing* t = nullptr);

#ifdef HAVE_CUDA
// step selects a version of the kernel; see kernel.cu.
constexpr int kGpuSteps = 2;
Result fhd_gpu(const Samples& s, const Points& p, Timing* t = nullptr, int step = kGpuSteps);
#endif
