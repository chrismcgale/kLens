#include "phasor_sum.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>

namespace phasor_sum {

Result sum_cpu(const Samples& s, const Points& p, Timing* t) {
    check_inputs(s, p);
    constexpr float kTwoPi = 2.0f * std::numbers::pi_v<float>;
    const long N = long(p.size()), M = long(s.size()), chunk = long(kSampleChunk);
    const float *kx = s.kx.data(), *ky = s.ky.data(), *kz = s.kz.data();
    const float *mu_re = s.mu_re.data(), *mu_im = s.mu_im.data();
    Result out{std::vector<float>(N), std::vector<float>(N)};

    const auto start = std::chrono::steady_clock::now();
// Dynamic, because laptop CPUs mix fast and slow cores: equal shares would leave the
// fast cores waiting for the slow ones.
#pragma omp parallel for schedule(dynamic, 64)
    for (long n = 0; n < N; ++n) {
        const float x = p.x[n], y = p.y[n], z = p.z[n];
        float re = 0, im = 0;
        for (long first = 0; first < M; first += chunk) {
            const long last = std::min(first + chunk, M);
            float r = 0, i = 0;
#pragma omp simd reduction(+ : r, i)
            for (long m = first; m < last; ++m) {
                const float phase = kTwoPi * (kx[m] * x + ky[m] * y + kz[m] * z);
                const float c = std::cos(phase), q = std::sin(phase);
                r += mu_re[m] * c - mu_im[m] * q;
                i += mu_im[m] * c + mu_re[m] * q;
            }
            re += r;
            im += i;
        }
        out.re[n] = re;
        out.im[n] = im;
    }
    const auto stop = std::chrono::steady_clock::now();
    if (t) t->kernel_ms = t->total_ms =
        std::chrono::duration<double, std::milli>(stop - start).count();
    return out;
}

}  // namespace phasor_sum
