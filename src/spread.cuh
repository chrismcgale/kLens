#pragma once
// The spreading function and its correction, for nufft.cu and realtime.cu.
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace klens::spreading {

constexpr int kMaxWidth = 8, kMaxDegree = 9;
constexpr int kBin = 8;  // cells on each side of a bin

struct Grid {
    int n[3];                                // fine grid
    int w;                                   // width of the spreading function in cells
    float poly[kMaxDegree + 1][kMaxWidth];   // es() on each of the w cells
};

// Cycles -> [-n/2, n/2) cells. The range is centred, so that points near k = 0 keep all their
// digits: a radial scan has most of its points there.
__device__ __forceinline__ float fold(float k, int n) {
    const float t = (k - rintf(k)) * float(n), half = float(n / 2);  // n is even
    return t >= half ? t - float(n) : t;
}

// First cell of the footprint of x, and the w weights.
// W is g.w as a constant of the compiler, because a division by a variable is slow.
template <int W> __device__ __forceinline__ int weights(const Grid& g, float x, float* out) {
    const float edge = x - 0.5f * float(W);
    const int first = int(ceilf(edge));
    const float v = 2.0f * (float(first) - edge) - 1.0f;  // [-1, 1)
    for (int i = 0; i < W; ++i) {
        float p = g.poly[W + 1][i];
        for (int d = W; d >= 0; --d) p = fmaf(p, v, g.poly[d][i]);
        out[i] = p;
    }
    return first;
}

__device__ __forceinline__ int wrap(int i, int n) { return i < 0 ? i + n : i >= n ? i - n : i; }

inline double es(double z, double beta) {
    return std::abs(z) >= 1 ? 0.0 : std::exp(beta * (std::sqrt(1 - z * z) - 1));
}

// Polynomial through es() at Chebyshev nodes on each cell of the footprint.
inline void fit(Grid& g, double beta) {
    // Degree w + 1: the fit error is then below the error of the function itself.
    const int count = g.w + 2;
    for (int cell = 0; cell < g.w; ++cell) {
        // Newton divided differences, then expansion to powers of v.
        std::vector<long double> x(count), f(count), poly(count, 0.0L), basis{1.0L};
        for (int i = 0; i < count; ++i) {
            x[i] = std::cos(std::numbers::pi_v<long double> * (i + 0.5L) / count);
            const double t = 0.5 * (double(x[i]) + 1) + cell - 0.5 * g.w;  // cells from the point
            f[i] = es(2 * t / g.w, beta);
        }
        for (int j = 1; j < count; ++j)
            for (int i = count - 1; i >= j; --i) f[i] = (f[i] - f[i - 1]) / (x[i] - x[i - j]);
        for (int j = 0; j < count; ++j) {
            for (std::size_t i = 0; i < basis.size(); ++i) poly[i] += f[j] * basis[i];
            std::vector<long double> next(basis.size() + 1, 0.0L);
            for (std::size_t i = 0; i < basis.size(); ++i) {
                next[i + 1] += basis[i];
                next[i] -= x[j] * basis[i];
            }
            basis = next;
        }
        for (int d = 0; d < count; ++d) g.poly[d][cell] = float(poly[d]);
    }
}

// 1 / (Fourier transform of the spreading function) at r = i - n / 2, by the midpoint rule.
inline std::vector<float> correction(int n, int fine, int w, double beta) {
    constexpr int kSteps = 2000;
    std::vector<float> c(n);
    for (int i = 0; i < n; ++i) {
        const double r = i - n / 2;
        double sum = 0;
        for (int s = 0; s < kSteps; ++s) {
            // z = sin(a) makes the integrand smooth at the ends.
            const double a = std::numbers::pi * ((s + 0.5) / kSteps - 0.5), z = std::sin(a);
            sum += es(z, beta) * std::cos(std::numbers::pi * r * w * z / fine) * std::cos(a);
        }
        c[i] = float(1 / (0.5 * w * sum * std::numbers::pi / kSteps));
    }
    return c;
}

inline int fine_length(int n, double upsampling, int w) {
    for (int m = std::max(int(std::ceil(upsampling * n)), 2 * (w + kBin));; ++m) {
        int r = m;
        for (int p : {2, 3, 5, 7})
            while (r % p == 0) r /= p;
        if (r == 1 && m % 2 == 0) return m;
    }
}

// Calls f with the width as std::integral_constant.
template <class F> void with_width(int w, const F& f) {
    [&]<int... I>(std::integer_sequence<int, I...>) {
        ((w == I + 2 ? f(std::integral_constant<int, I + 2>{}) : void()), ...);
    }(std::make_integer_sequence<int, kMaxWidth - 1>{});
}

// Sets the width and the function for a tolerance, and returns beta. The error falls as
// exp(-rate w). The constants are set from the measured 3D error, and the tests check them. A wider
// function at 1.25 does not help in single precision: the correction then amplifies the rounding
// noise more than the function gains.
inline double set_function(Grid& g, double tolerance, double upsampling) {
    if (!(tolerance >= (upsampling == 2.0 ? 1e-5 : 1e-4)))
        throw std::invalid_argument("single precision cannot reach this tolerance");
    const double rate = std::numbers::pi * std::sqrt(1 - 1 / upsampling);
    const double constant = upsampling == 2.0 ? 10 : 4;
    g.w = std::max(int(std::ceil(std::log(constant / tolerance) / rate)), 2);
    const double beta =
        (upsampling == 2.0 ? 2.30 : 0.97 * std::numbers::pi * (1 - 0.5 / upsampling)) * g.w;
    fit(g, beta);
    return beta;
}

}  // namespace klens::spreading
