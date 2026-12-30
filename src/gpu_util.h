#pragma once
// Small helpers shared by the CUDA files.
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace klens::gpu {

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Memory on the card that frees itself. Contents start undefined.
template <class T>
class Buffer {
public:
    Buffer() = default;
    explicit Buffer(std::size_t n) : n_(n) {
        if (n) check(cudaMalloc(&ptr_, n * sizeof(T)), "cudaMalloc");
    }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
        check(cudaMemcpy(ptr_, v.data(), n_ * sizeof(T), cudaMemcpyHostToDevice), "copy to GPU");
    }
    ~Buffer() { cudaFree(ptr_); }
    Buffer(Buffer&& o) noexcept
        : ptr_(std::exchange(o.ptr_, nullptr)), n_(std::exchange(o.n_, 0)) {}
    Buffer& operator=(Buffer&& o) noexcept {
        std::swap(ptr_, o.ptr_);
        std::swap(n_, o.n_);
        return *this;
    }
    T* get() const { return ptr_; }
    std::size_t size() const { return n_; }
    void zero() { check(cudaMemset(ptr_, 0, n_ * sizeof(T)), "memset"); }
    std::vector<T> read() const {
        std::vector<T> v(n_);
        check(cudaMemcpy(v.data(), ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost), "copy from GPU");
        return v;
    }

private:
    T* ptr_ = nullptr;
    std::size_t n_ = 0;
};

// Host memory that the card can copy without a staging step.
template <class T>
class PinnedBuffer {
public:
    explicit PinnedBuffer(std::size_t n) : n_(n) {
        check(cudaMallocHost(&ptr_, n * sizeof(T)), "cudaMallocHost");
    }
    ~PinnedBuffer() { cudaFreeHost(ptr_); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    T* get() const { return ptr_; }
    std::size_t size() const { return n_; }

private:
    T* ptr_ = nullptr;
    std::size_t n_;
};

}  // namespace klens::gpu
