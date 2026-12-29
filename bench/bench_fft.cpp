// Usage: bench_fft [FFT size] [runs]
// Times the direct sum (best kernel) against a cuFFT 2D transform for the beam pattern of a
// square half-wavelength array, as the number of elements grows. Prints CSV.
#include "args.h"
#include "fft.h"
#include "scenes.h"
#include <cstdio>
#include <exception>

using namespace phasor_sum;

int main(int argc, char** argv) try {
    const int L = argc > 1 ? positive_int(argv[1]) : 256;
    const int runs = argc > 2 ? positive_int(argv[2]) : 30;
    ArrayFft fft(L);
    const Points all = ArrayFft::points(L);
    Points few;  // 64 chosen directions: every (size / 64)th point of the grid
    for (std::size_t n = 0; n < all.size(); n += all.size() / 64 + 1) {
        few.x.push_back(all.x[n]);
        few.y.push_back(all.y[n]);
        few.z.push_back(all.z[n]);
    }

    std::printf("method,fft_size,points,elements,runs,kernel_ms,kernel_min_ms,kernel_max_ms,"
                "total_ms\n");
    for (int side : {2, 4, 8, 16, 32, 64, 128}) {
        if (side > L) break;
        const Samples s = array_snapshot(side, look(0.3, -0.2));
        const auto row = [&](const char* name, std::size_t points, const Spread& t) {
            std::printf("%s,%d,%zu,%zu,%d,%.5f,%.5f,%.5f,%.5f\n", name, L, points, s.size(), runs,
                        t.kernel_ms, t.kernel_min_ms, t.kernel_max_ms, t.total_ms);
            std::fflush(stdout);
        };
        const auto direct = [&](const Points& p) {
            return measure([&] {
                Timing t;
                sum_gpu(s, p, &t);
                return t;
            }, runs);
        };
        row("fft", all.size(), measure([&] {
            Timing t;
            fft.run(s, side, &t);
            return t;
        }, runs));
        row("direct", all.size(), direct(all));
        row("direct", few.size(), direct(few));
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\nusage: bench_fft [FFT size] [runs]\n", e.what());
    return 2;
}
