#include "fhd.h"
#include <chrono>
#include <cmath>

Result fhd_cpu(const Samples& s, const Points& p, Timing* t) {
    const float two_pi = 6.2831853f;
    const long N = long(p.size()), M = long(s.size());
    const float *kx = s.kx.data(), *ky = s.ky.data(), *kz = s.kz.data();
    const float *rMu = s.rMu.data(), *iMu = s.iMu.data();
    Result out{std::vector<float>(N), std::vector<float>(N)};

    const auto start = std::chrono::steady_clock::now();
// Dynamic, because laptop CPUs mix fast and slow cores: equal shares would leave the
// fast cores waiting for the slow ones.
#pragma omp parallel for schedule(dynamic, 64)
    for (long n = 0; n < N; ++n) {
        const float x = p.x[n], y = p.y[n], z = p.z[n];
        float r = 0, i = 0;
#pragma omp simd reduction(+ : r, i)
        for (long m = 0; m < M; ++m) {
            const float phase = two_pi * (kx[m] * x + ky[m] * y + kz[m] * z);
            const float c = std::cos(phase), q = std::sin(phase);
            r += rMu[m] * c - iMu[m] * q;
            i += iMu[m] * c + rMu[m] * q;
        }
        out.r[n] = r;
        out.i[n] = i;
    }
    const auto stop = std::chrono::steady_clock::now();
    if (t) t->kernel_ms = t->total_ms =
        std::chrono::duration<double, std::milli>(stop - start).count();
    return out;
}
