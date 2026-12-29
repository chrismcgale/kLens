// Usage: bench_fhd [grid side] [samples] [runs]
#include "scenes.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <omp.h>

using Fn = std::function<Result(const Samples&, const Points&, Timing*)>;

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t h = v.size() / 2;
    return v.size() % 2 ? v[h] : 0.5 * (v[h - 1] + v[h]);
}

static Timing measure(const Fn& f, const Samples& s, const Points& p, int runs) {
    // Warm up for half a second, not counted, so clocks have time to rise.
    const double start = omp_get_wtime();
    do f(s, p, nullptr); while (omp_get_wtime() - start < 0.5);
    std::vector<double> kernel, total;
    for (int i = 0; i < runs; ++i) {
        Timing t;
        f(s, p, &t);
        kernel.push_back(t.kernel_ms);
        total.push_back(t.total_ms);
    }
    return {median(kernel), median(total)};
}

int main(int argc, char** argv) try {
    const int side = argc > 1 ? std::atoi(argv[1]) : 64;
    const int M = argc > 2 ? std::atoi(argv[2]) : 2048;
    const int runs = argc > 3 ? std::atoi(argv[3]) : 30;
    if (side < 1 || M < 1 || runs < 1) {
        std::fprintf(stderr, "usage: bench_fhd [grid side] [samples] [runs], all positive\n");
        return 2;
    }
    const Samples s = random_samples(M, 0.5f * side, 1);
    const Points p = cube_grid(side);
    const double terms = double(p.size()) * M;
    std::printf("%zu points, %d samples, median of %d runs\n", p.size(), M, runs);

    const Timing c = measure(fhd_cpu, s, p, runs);
    std::printf("CPU, %d threads, float, SIMD: %8.2f ms  (%.2f G terms/s)\n",
                omp_get_max_threads(), c.kernel_ms, terms / c.kernel_ms * 1e-6);
#ifdef HAVE_CUDA
    for (int step = 1; step <= kGpuSteps; ++step) {
        const Timing g = measure(
            [step](const Samples& a, const Points& b, Timing* t) { return fhd_gpu(a, b, t, step); },
            s, p, runs);
        std::printf("GPU step %d: kernel %8.2f ms  (%.2f G terms/s)  %.1fx | with copies %8.2f ms  %.1fx\n",
                    step, g.kernel_ms, terms / g.kernel_ms * 1e-6, c.kernel_ms / g.kernel_ms,
                    g.total_ms, c.total_ms / g.total_ms);
    }
    std::printf("Quote a speedup only for a step that passes 'test_fhd gpu <step>'.\n");
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
}
