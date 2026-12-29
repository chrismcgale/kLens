#include "scenes.h"
#ifdef PHASOR_SUM_HAVE_CUDA
#include "../bench/fft.h"
#endif
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

using namespace phasor_sum;

namespace {

struct Backend {
    std::string name;
    std::function<Result(const Samples&, const Points&)> run;
};

// The CPU baseline, then each GPU step. A GPU build without a usable GPU fails here.
std::vector<Backend> backends() {
    std::vector<Backend> all{{"cpu", [](const Samples& s, const Points& p) { return sum_cpu(s, p); }}};
#ifdef PHASOR_SUM_HAVE_CUDA
    for (int step = 1; step <= kGpuSteps; ++step)
        all.push_back({"gpu step " + std::to_string(step), [step](const Samples& s, const Points& p) {
                           return sum_gpu(s, p, nullptr, step);
                       }});
#endif
    return all;
}

double magnitude(const Result& a, std::size_t n) { return std::hypot(a.re[n], a.im[n]); }

// Largest error at any point, relative to the largest reference magnitude.
double max_error(const Result& a, const Result& ref) {
    REQUIRE(a.re.size() == ref.re.size());
    REQUIRE(a.im.size() == ref.im.size());
    double error = 0, peak = 0;
    for (std::size_t n = 0; n < ref.re.size(); ++n) {
        const double e = std::hypot(double(a.re[n]) - ref.re[n], double(a.im[n]) - ref.im[n]);
        if (!(e <= 1e30)) return std::numeric_limits<double>::infinity();  // also catches NaN
        error = std::max(error, e);
        peak = std::max(peak, magnitude(ref, n));
    }
    return error / peak;
}

void against_reference(const Samples& s, const Points& p) {
    const Result ref = sum_reference(s, p);
    for (const Backend& b : backends()) {
        INFO(b.name);
        CHECK(max_error(b.run(s, p), ref) < 1e-4);
    }
}

}  // namespace

TEST_CASE("a quarter cycle turns 1 into +j") {  // catches a wrong sign or a missing 2 pi
    for (const Backend& b : backends()) {
        INFO(b.name);
        const Result a = b.run({{1}, {0}, {0}, {1}, {0}}, {{0.25f}, {0}, {0}});
        CHECK(std::hypot(a.re[0], a.im[0] - 1.0) < 1e-5);
        const Result c = b.run({{0}, {1}, {0}, {0}, {1}}, {{0}, {0.25f}, {0}});  // mu = j
        CHECK(std::hypot(c.re[0] + 1.0, c.im[0]) < 1e-5);
    }
}

TEST_CASE("every kernel agrees with the double-precision sum") {
    against_reference(random_samples(777, 16, 1), {{0.3f}, {-0.2f}, {0.1f}});  // one point
    against_reference(random_samples(1, 16, 4), cube_grid(5));                 // one sample
    // 1331 points and 777 samples: neither is a multiple of the block size.
    against_reference(random_samples(777, 16, 2), cube_grid(11));
    against_reference(random_samples(2048, 32, 3), cube_grid(16));  // MRI-sized phases
}

TEST_CASE("more samples than one launch takes") {
    against_reference(random_samples(3 * kSampleChunk + 5, 8, 5), cube_grid(3));
}

#ifdef PHASOR_SUM_HAVE_CUDA
TEST_CASE("more points than one launch takes") {
    // 2^30 terms per launch and 65536 samples per chunk give 16384 points per launch.
    const Samples s = random_samples(kSampleChunk, 4, 6);
    const Points p = cube_grid(26);  // 17576 points
    CHECK(max_error(sum_gpu(s, p), sum_cpu(s, p)) < 1e-4);
}
#endif

// Regression: a single float running sum stopped at 2^24.
TEST_CASE("a coherent sum of more than 2^24 samples keeps growing") {
    const std::size_t M = (std::size_t(1) << 24) + (std::size_t(1) << 22);
    Samples s;
    s.kx.assign(M, 0);
    s.ky.assign(M, 0);
    s.kz.assign(M, 0);
    s.mu_re.assign(M, 1);
    s.mu_im.assign(M, 0);
    for (const Backend& b : backends()) {
        INFO(b.name);
        CHECK(std::fabs(b.run(s, {{0}, {0}, {0}}).re[0] / double(M) - 1.0) < 1e-6);
    }
}

// Regression: no points made the GPU launch fail.
TEST_CASE("no samples gives zeros and no points gives no output") {
    for (const Backend& b : backends()) {
        INFO(b.name);
        const Result none = b.run({}, cube_grid(3));
        REQUIRE(none.re.size() == 27);
        CHECK(std::all_of(none.re.begin(), none.re.end(), [](float v) { return v == 0; }));
        CHECK(std::all_of(none.im.begin(), none.im.end(), [](float v) { return v == 0; }));
        CHECK(b.run(random_samples(5, 1, 1), {}).re.empty());
        CHECK(b.run({}, {}).re.empty());
    }
}

// Regression: a short array was read past its end.
TEST_CASE("arrays of different lengths are refused") {
    Samples s = random_samples(100, 1, 1);
    s.mu_im.pop_back();
    Points p = cube_grid(3);
    p.z.pop_back();
    CHECK_THROWS_AS(sum_reference(s, cube_grid(2)), std::invalid_argument);
    for (const Backend& b : backends()) {
        INFO(b.name);
        CHECK_THROWS_AS(b.run(s, cube_grid(2)), std::invalid_argument);
        CHECK_THROWS_AS(b.run(random_samples(10, 1, 1), p), std::invalid_argument);
    }
#ifdef PHASOR_SUM_HAVE_CUDA
    CHECK_THROWS_AS(sum_gpu({}, {}, nullptr, 0), std::invalid_argument);
    CHECK_THROWS_AS(sum_gpu({}, {}, nullptr, kGpuSteps + 1), std::invalid_argument);
#endif
}

// Regression: one step divided by zero and returned no points without an error.
TEST_CASE("a look grid needs two steps") {
    CHECK_THROWS_AS(look_grid(1), std::invalid_argument);
    CHECK(look_grid(3).size() == 5);
}

TEST_CASE("the beam points at the source") {
    const int side = 16, steps = 201;
    const Direction source = look(0.30, -0.20);  // on the look grid
    const Samples s = array_snapshot(side, source);
    const Points p = look_grid(steps);
    // Half-wavelength spacing puts the first null 2 / side from the peak in u.
    const Direction d = look(source.x + 2.0 / side, source.y);
    for (const Backend& b : backends()) {
        INFO(b.name);
        const Result a = b.run(s, p);
        std::size_t best = 0;
        for (std::size_t n = 0; n < p.size(); ++n)
            if (magnitude(a, n) > magnitude(a, best)) best = n;
        CHECK(std::hypot(p.x[best] - source.x, p.y[best] - source.y) < 1e-3);
        CHECK(std::fabs(magnitude(a, best) / (side * side) - 1) < 1e-4);
        const Result null = b.run(s, {{float(d.x)}, {float(d.y)}, {float(d.z)}});
        CHECK(magnitude(null, 0) / (side * side) < 1e-4);
    }
}

#ifdef PHASOR_SUM_HAVE_CUDA
TEST_CASE("the direct sum and a 2D FFT give the same beam pattern") {
    const int side = 12, L = 64;
    const Samples s = array_snapshot(side, look(0.37, -0.11));
    const Points p = ArrayFft::points(L);
    ArrayFft fft(L);
    const auto& grid = fft.run(s, side);
    for (const Backend& b : backends()) {
        INFO(b.name);
        const Result a = b.run(s, p);
        double error = 0;
        for (std::size_t n = 0; n < p.size(); ++n)
            error = std::max(error, std::fabs(magnitude(a, n) - std::hypot(grid[n].x, grid[n].y)));
        CHECK(error / (side * side) < 1e-4);
    }
}
#endif
