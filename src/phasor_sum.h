#pragma once
#include <cstddef>
#include <vector>

// F(x_n) = sum over m of mu_m * exp(+j 2 pi k_m . x_n)
//
// MRI:          k_m in cycles/m, x_n in m, mu_m = conj(phi_m) * d_m
// Beamforming:  k_m = -p_m / lambda, x_n = unit look direction, mu_m = taper_m * s_m
// k . x is in cycles in both cases.
//
// Inputs are not checked for NaN or infinity. A float holds about 7 digits, so a phase of
// 10^4 cycles has an error of about 10^-3 cycles.

namespace phasor_sum {

struct Samples {  // M inputs
    std::vector<float> kx, ky, kz, mu_re, mu_im;
    std::size_t size() const { return kx.size(); }
};

struct Points {  // N places to evaluate the sum
    std::vector<float> x, y, z;
    std::size_t size() const { return x.size(); }
};

struct Result {  // N outputs
    std::vector<float> re, im;
};

struct Timing {
    double kernel_ms = 0;  // the sum alone
    double total_ms = 0;   // GPU: also the allocations and the copies to and from the card
};

// Throws std::invalid_argument if the arrays of one struct have different lengths.
void check_inputs(const Samples& s, const Points& p);

// Double precision, one thread. Slow; the tests compare against it.
Result sum_reference(const Samples& s, const Points& p);

// Single precision, all OpenMP threads, vectorised. The baseline for any speedup.
Result sum_cpu(const Samples& s, const Points& p, Timing* t = nullptr);

#ifdef PHASOR_SUM_HAVE_CUDA
// `step` selects a version of the kernel; see kernel.cu.
inline constexpr int kGpuSteps = 4;
Result sum_gpu(const Samples& s, const Points& p, Timing* t = nullptr, int step = kGpuSteps);
#endif

// The sum runs over at most this many samples before it adds to the float total. Without
// this limit, a float running sum stops growing at 2^24.
inline constexpr std::size_t kSampleChunk = 1 << 16;

}  // namespace phasor_sum
