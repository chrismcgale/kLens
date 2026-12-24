// Usage: test_fhd cpu | test_fhd gpu [step]
#include "scenes.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <string>

using Fn = std::function<Result(const Samples&, const Points&, Timing*)>;
static int failures = 0;

static void report(const char* name, bool ok, double value, const char* what) {
    std::printf("%s  %-34s %s = %.3g\n", ok ? "PASS" : "FAIL", name, what, value);
    if (!ok) ++failures;
}

static double magnitude(const Result& a, std::size_t n) { return std::hypot(a.r[n], a.i[n]); }

// Largest error at any point, relative to the largest reference magnitude.
static double max_error(const Result& a, const Result& ref) {
    double err = 0, peak = 0;
    for (std::size_t n = 0; n < ref.r.size(); ++n) {
        const double e = std::hypot(double(a.r[n]) - ref.r[n], double(a.i[n]) - ref.i[n]);
        if (!(e <= 1e30)) return INFINITY;  // also catches NaN
        err = std::max(err, e);
        peak = std::max(peak, magnitude(ref, n));
    }
    return err / peak;
}

static void against_reference(const Fn& f, const char* name, const Samples& s, const Points& p) {
    const double e = max_error(f(s, p, nullptr), fhd_reference(s, p));
    report(name, e < 1e-4, e, "max relative error");
}

int main(int argc, char** argv) try {
    const std::string which = argc > 1 ? argv[1] : "cpu";
    Fn f;
    if (which == "cpu") f = fhd_cpu;
#ifdef HAVE_CUDA
    const int step = argc > 2 ? std::atoi(argv[2]) : kGpuSteps;
    if (which == "gpu")
        f = [step](const Samples& s, const Points& p, Timing* t) { return fhd_gpu(s, p, t, step); };
#endif
    if (!f) {
        std::fprintf(stderr, "'%s' is not available in this build\n", which.c_str());
        return 2;
    }

    {   // A quarter cycle turns 1 into +j. Catches a wrong sign or a missing 2 pi.
        const Result a = f({{1}, {0}, {0}, {1}, {0}}, {{0.25f}, {0}, {0}}, nullptr);
        const double e = std::hypot(a.r[0], a.i[0] - 1.0);
        report("quarter cycle gives +j", e < 1e-5, e, "error");
    }
    {   // Same with mu = j, which must give -1.
        const Result a = f({{0}, {1}, {0}, {0}, {1}}, {{0}, {0.25f}, {0}}, nullptr);
        const double e = std::hypot(a.r[0] + 1.0, a.i[0]);
        report("imaginary input gives -1", e < 1e-5, e, "error");
    }
    against_reference(f, "one point", random_samples(777, 16, 1), {{0.3f}, {-0.2f}, {0.1f}});
    {   // 1331 points and 777 samples: neither is a multiple of a likely block size.
        against_reference(f, "sizes not multiples of block", random_samples(777, 16, 2),
                          cube_grid(11));
    }
    against_reference(f, "MRI-sized phases", random_samples(2048, 32, 3), cube_grid(16));
    {   // Beamformer: the peak must land on the source with gain = element count.
        const int side = 16, steps = 201;
        const Direction source = look(0.30, -0.20);  // on the look grid
        const Samples s = array_snapshot(side, source);
        const Points p = look_grid(steps);
        const Result a = f(s, p, nullptr);
        std::size_t best = 0;
        for (std::size_t n = 0; n < p.size(); ++n)
            if (magnitude(a, n) > magnitude(a, best)) best = n;
        const double miss = std::hypot(p.x[best] - source.x, p.y[best] - source.y);
        report("beam points at the source", miss < 1e-3, miss, "miss in (u, v)");
        const double gain = magnitude(a, best) / (side * side);
        report("peak gain is the element count", std::fabs(gain - 1) < 1e-4, gain, "gain / elements");

        // Half-wavelength spacing puts the first null 2/side from the peak in u.
        const Direction d = look(source.x + 2.0 / side, source.y);
        const double null = magnitude(f(s, {{float(d.x)}, {float(d.y)}, {float(d.z)}}, nullptr), 0) /
                            (side * side);
        report("first null", null < 1e-4, null, "level / peak");
    }
    std::printf("%d failed\n", failures);
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
}
