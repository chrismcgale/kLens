#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cuda_runtime.h>
#include <thread>

// The largest drop of free memory on the card, sampled each millisecond.
class MemoryWatch {
public:
    MemoryWatch() : start_(free_bytes()), low_(start_), thread_([this] {
        while (!stop_) {
            low_ = std::min(low_.load(), free_bytes());
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }) {}
    ~MemoryWatch() {
        stop_ = true;
        thread_.join();
    }
    double peak_mib() const { return double(start_ - low_) / (1 << 20); }

private:
    static std::size_t free_bytes() {
        std::size_t f = 0, total = 0;
        cudaMemGetInfo(&f, &total);
        return f;
    }
    std::size_t start_;
    std::atomic<std::size_t> low_;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};
