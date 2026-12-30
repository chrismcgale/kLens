// Baseline: VkFFT with zero-pad pruning and its built-in convolution.
#define VKFFT_BACKEND 1
#include <vkFFT.h>

#include "methods.h"
#include <cuda.h>
#include <cstdint>

using C = cufftComplex;
using klens::voxels;
using klens::gpu::Buffer;

namespace {

void check_vk(VkFFTResult r, const char* what) {
    if (r != VKFFT_SUCCESS)
        throw std::runtime_error(std::string(what) + ": VkFFT error " + std::to_string(int(r)));
}

class PaddedVkfft : public Method {
public:
    PaddedVkfft(const Problem& p, const Settings& s)
        : g_(padded_shape(p.n)), coils_(p.coils), batch_(s.batch),
          kernel_(voxels(g_.l) * s.batch) {
        if (coils_ % batch_) throw std::invalid_argument("the batch must divide the coils");
        point_spread(p, s, g_, kernel_.get());
        // VkFFT wants one kernel for each member of the batch.
        for (int b = 1; b < batch_; ++b)
            klens::gpu::check(cudaMemcpy(kernel_.get() + b * voxels(g_.l), kernel_.get(),
                                         voxels(g_.l) * sizeof(C), cudaMemcpyDeviceToDevice),
                              "kernel copy");
        cudaGetDevice(&device_);
        bytes_ = voxels(g_.l) * batch_ * sizeof(C);
        kernel_ptr_ = kernel_.get();
        VkFFTConfiguration c{};
        const int dims = g_.l[0] == 1 ? 2 : 3;
        c.FFTdim = dims;
        c.coordinateFeatures = std::uint64_t(batch_);
        for (int a = 0; a < dims; ++a) c.size[a] = std::uint64_t(g_.l[2 - a]);  // size[0] is contiguous
        c.device = &device_;
        c.bufferSize = &bytes_;
        c.normalize = 1;

        VkFFTConfiguration k = c;  // the transform of the kernel, without zeros to skip
        k.kernelConvolution = 1;
        k.buffer = &kernel_ptr_;
        VkFFTApplication once{};
        check_vk(initializeVkFFT(&once, k), "kernel plan");
        VkFFTLaunchParams none{};
        check_vk(VkFFTAppend(&once, -1, &none), "kernel FFT");
        klens::gpu::check(cudaDeviceSynchronize(), "kernel FFT");
        deleteVkFFT(&once);

        grid_ = Buffer<C>(voxels(g_.l) * batch_);
        grid_ptr_ = grid_.get();
        c.performConvolution = 1;
        c.kernel = &kernel_ptr_;
        c.kernelSize = &bytes_;
        c.buffer = &grid_ptr_;
        for (int a = 0; a < dims; ++a) {
            c.performZeropadding[a] = s.zero_pad_axes >> a & 1;
            c.fft_zeropad_left[a] = std::uint64_t(g_.n[2 - a]);
            c.fft_zeropad_right[a] = c.size[a];
        }
        check_vk(initializeVkFFT(&app_, c), "convolution plan");
    }
    ~PaddedVkfft() override { deleteVkFFT(&app_); }
    void apply(const C* x, const C* maps, C* y) override {
        const std::size_t n = voxels(g_.n);
        klens::gpu::check(cudaMemsetAsync(y, 0, n * sizeof(C)), "memset");
        for (int c = 0; c < coils_; c += batch_) {
            to_grid(x, maps + c * n, g_, batch_, grid_.get());
            VkFFTLaunchParams none{};
            check_vk(VkFFTAppend(&app_, -1, &none), "convolution");
            from_grid(grid_.get(), maps + c * n, g_, batch_, y);
        }
    }

private:
    Padded g_;
    int coils_, batch_;
    Buffer<C> kernel_, grid_;
    void *kernel_ptr_ = nullptr, *grid_ptr_ = nullptr;
    CUdevice device_ = 0;
    pfUINT bytes_ = 0;
    VkFFTApplication app_{};
};

}  // namespace

std::unique_ptr<Method> make_padded_vkfft(const Problem& p, const Settings& s) {
    return std::make_unique<PaddedVkfft>(p, s);
}
