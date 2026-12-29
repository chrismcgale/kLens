#pragma once
// The beam pattern of a side x side half-wavelength array with a 2D FFT (cuFFT).
//
// Element i sits at (i - c) / 2 wavelengths, c = (side - 1) / 2. At u = 2a / L the phase of
// k . x is -(i - c) a / L cycles. So the sum is a forward FFT of the samples, padded with
// zeros to L x L, times a unit factor that does not change the magnitude.
#include "phasor_sum.h"
#include <chrono>
#include <cufft.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

class ArrayFft {
public:
    explicit ArrayFft(int L) : L_(L), grid_(std::size_t(L) * L) {
        check(cudaMalloc(&device_, grid_.size() * sizeof(cufftComplex)) == cudaSuccess, "cudaMalloc");
        check(cufftPlan2d(&plan_, L, L, CUFFT_C2C) == CUFFT_SUCCESS, "cufftPlan2d");
    }
    ~ArrayFft() {
        cufftDestroy(plan_);
        cudaFree(device_);
    }
    ArrayFft(const ArrayFft&) = delete;
    ArrayFft& operator=(const ArrayFft&) = delete;

    // The samples must be in the order of array_snapshot: index i * side + j, side <= L.
    // kernel_ms covers the transform alone, total_ms also the copies.
    const std::vector<cufftComplex>& run(const phasor_sum::Samples& s, int side,
                                         phasor_sum::Timing* t = nullptr) {
        check(side <= L_ && s.size() == std::size_t(side) * side, "array does not fit the FFT");
        using clock = std::chrono::steady_clock;
        const auto ms = [](clock::duration d) {
            return std::chrono::duration<double, std::milli>(d).count();
        };
        const std::size_t bytes = grid_.size() * sizeof(cufftComplex);
        const auto t0 = clock::now();
        grid_.assign(grid_.size(), {0, 0});
        for (int i = 0; i < side; ++i)
            for (int j = 0; j < side; ++j)
                grid_[std::size_t(i) * L_ + j] = {s.mu_re[i * side + j], s.mu_im[i * side + j]};
        check(cudaMemcpy(device_, grid_.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess,
              "copy to GPU");
        check(cudaDeviceSynchronize() == cudaSuccess, "sync");
        const auto t1 = clock::now();
        check(cufftExecC2C(plan_, device_, device_, CUFFT_FORWARD) == CUFFT_SUCCESS, "FFT");
        check(cudaDeviceSynchronize() == cudaSuccess, "sync");
        const auto t2 = clock::now();
        check(cudaMemcpy(grid_.data(), device_, bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
              "copy from GPU");
        if (t) *t = {ms(t2 - t1), ms(clock::now() - t0)};
        return grid_;  // entry a * L + b is the direction (u(a), v(b))
    }

    // Direction cosine of FFT bin a: 2a / L, wrapped to [-1, 1).
    static double cosine(int a, int L) { return 2.0 * (a < (L + 1) / 2 ? a : a - L) / L; }

    // All L x L directions of the FFT as points for the direct sum. kz is 0 for a planar
    // array, so z does not matter.
    static phasor_sum::Points points(int L) {
        phasor_sum::Points p;
        for (int a = 0; a < L; ++a)
            for (int b = 0; b < L; ++b) {
                p.x.push_back(float(cosine(a, L)));
                p.y.push_back(float(cosine(b, L)));
                p.z.push_back(0.f);
            }
        return p;
    }

private:
    static void check(bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("ArrayFft: ") + what);
    }
    int L_;
    std::vector<cufftComplex> grid_;
    cufftComplex* device_ = nullptr;
    cufftHandle plan_ = 0;
};
