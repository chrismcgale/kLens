// Usage: bench_sum [grid side] [samples] [runs]
// Prints CSV to standard output: one row for the CPU and one for each GPU step.
#include "args.h"
#include "scenes.h"
#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <omp.h>

using namespace phasor_sum;
using Fn = std::function<Result(const Samples&, const Points&, Timing*)>;

int main(int argc, char** argv) try {
    const int side = argc > 1 ? positive_int(argv[1]) : 64;
    const int M = argc > 2 ? positive_int(argv[2]) : 2048;
    const int runs = argc > 3 ? positive_int(argv[3]) : 30;
    const Samples s = random_samples(M, 0.5f * side, 1);
    const Points p = cube_grid(side);
    const double terms = double(p.size()) * M;

    std::printf("backend,threads,points,samples,runs,kernel_ms,kernel_min_ms,kernel_max_ms,"
                "total_ms,gterms_per_s\n");
    const auto row = [&](const char* name, int threads, const Fn& f) {
        const Spread t = measure([&] {
            Timing timing;
            f(s, p, &timing);
            return timing;
        }, runs);
        std::printf("%s,%d,%zu,%d,%d,%.4f,%.4f,%.4f,%.4f,%.2f\n", name, threads, p.size(), M, runs,
                    t.kernel_ms, t.kernel_min_ms, t.kernel_max_ms, t.total_ms,
                    terms / t.kernel_ms * 1e-6);
        std::fflush(stdout);
    };
    row("cpu", omp_get_max_threads(), sum_cpu);
#ifdef PHASOR_SUM_HAVE_CUDA
    const char* names[kGpuSteps] = {"gpu_step1", "gpu_step2", "gpu_step3", "gpu_step4"};
    for (int step = 1; step <= kGpuSteps; ++step)
        row(names[step - 1], 0, [step](const Samples& a, const Points& b, Timing* t) {
            return sum_gpu(a, b, t, step);
        });
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\nusage: bench_sum [grid side] [samples] [runs]\n", e.what());
    return 2;
}
