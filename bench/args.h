#pragma once
#include "phasor_sum.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

inline int positive_int(const char* text) {
    int v = 0;
    const char* end = text + std::strlen(text);
    const auto [ptr, ec] = std::from_chars(text, end, v);
    if (ec != std::errc() || ptr != end || v <= 0)
        throw std::invalid_argument("not a positive integer: " + std::string(text));
    return v;
}

struct Spread {
    double kernel_ms, kernel_min_ms, kernel_max_ms, total_ms;
};

inline double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t h = v.size() / 2;
    return v.size() % 2 ? v[h] : 0.5 * (v[h - 1] + v[h]);
}

// Warms up for half a second, not counted, so that the clocks have time to rise.
// `once` runs the work one time and returns its Timing.
template <class F>
Spread measure(const F& once, int runs) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    do once();
    while (clock::now() - start < std::chrono::milliseconds(500));
    std::vector<double> kernel, total;
    for (int i = 0; i < runs; ++i) {
        const phasor_sum::Timing t = once();
        kernel.push_back(t.kernel_ms);
        total.push_back(t.total_ms);
    }
    const auto [lo, hi] = std::minmax_element(kernel.begin(), kernel.end());
    return {median(kernel), *lo, *hi, median(total)};
}
