#include "realtime.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <complex>
#include <numbers>
#include <random>

using namespace klens;

namespace {

using Z = std::complex<double>;
using Values = std::vector<cufftComplex>;

struct Path {  // a trajectory in host memory
    std::vector<float> k0, k1, k2;
    std::size_t size() const { return k0.size(); }
};
struct OnCard {
    gpu::Buffer<float> k0, k1, k2;
    explicit OnCard(const Path& p) : k0(p.k0), k1(p.k1), k2(p.k2) {}
    operator Trajectory() const { return {k0.get(), k1.get(), k2.get(), k0.size()}; }
};

Path random_path(std::size_t count, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    Path p;
    for (std::size_t m = 0; m < count; ++m) {
        p.k0.push_back(u(gen));
        p.k1.push_back(u(gen));
        p.k2.push_back(u(gen));
    }
    // The ends of the range, the centre, and one point many times (the centre of a radial scan).
    const std::vector<float> special{-0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.4999999f, -1e-9f};
    for (std::size_t i = 0; i < special.size() && i < count; ++i)
        p.k0[i] = p.k1[i] = p.k2[i] = special[i];
    return p;
}

Values random_values(std::size_t count, unsigned seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> g;
    Values v(count);
    for (auto& a : v) a = {g(gen), g(gen)};
    return v;
}

Z z(cufftComplex a) { return {a.x, a.y}; }

double phase(const Path& p, std::size_t m, Shape n, int i0, int i1, int i2) {
    return 2 * std::numbers::pi * (double(p.k0[m]) * (i0 - n[0] / 2) +
                                   double(p.k1[m]) * (i1 - n[1] / 2) +
                                   double(p.k2[m]) * (i2 - n[2] / 2));
}

std::vector<Z> direct_type1(const Path& p, const std::vector<Z>& d, Shape n) {
    std::vector<Z> f(voxels(n));
#pragma omp parallel for collapse(3) num_threads(6)
    for (int i0 = 0; i0 < n[0]; ++i0)
        for (int i1 = 0; i1 < n[1]; ++i1)
            for (int i2 = 0; i2 < n[2]; ++i2) {
                Z sum = 0;
                for (std::size_t m = 0; m < p.size(); ++m)
                    sum += d[m] * std::polar(1.0, phase(p, m, n, i0, i1, i2));
                f[(std::size_t(i0) * n[1] + i1) * n[2] + i2] = sum;
            }
    return f;
}

std::vector<Z> direct_type2(const Path& p, const std::vector<Z>& f, Shape n) {
    std::vector<Z> d(p.size());
#pragma omp parallel for num_threads(6)
    for (std::size_t m = 0; m < p.size(); ++m) {
        Z sum = 0;
        std::size_t at = 0;
        for (int i0 = 0; i0 < n[0]; ++i0)
            for (int i1 = 0; i1 < n[1]; ++i1)
                for (int i2 = 0; i2 < n[2]; ++i2)
                    sum += f[at++] * std::polar(1.0, -phase(p, m, n, i0, i1, i2));
        d[m] = sum;
    }
    return d;
}

std::vector<Z> wide(const Values& v) {
    std::vector<Z> out;
    for (auto a : v) out.push_back(z(a));
    return out;
}

double relative_error(const Values& a, const std::vector<Z>& ref) {
    REQUIRE(a.size() == ref.size());
    double error = 0, norm = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        error += std::norm(z(a[i]) - ref[i]);
        norm += std::norm(ref[i]);
    }
    return std::isfinite(error) ? std::sqrt(error / norm) : INFINITY;
}

}  // namespace

TEST_CASE("types 1 and 2 agree with the direct sum to the requested tolerance") {
    const Shape n = GENERATE(Shape{16, 21, 30}, Shape{1, 33, 40}, Shape{12, 12, 12},
                             Shape{26, 28, 30});
    const double upsampling = GENERATE(1.25, 2.0);
    const double tolerance = GENERATE(1e-2, 1e-3, 1e-4, 1e-5);
    if (tolerance < Nufft::smallest_tolerance(upsampling)) return;
    CAPTURE(n[0], n[1], n[2], upsampling, tolerance);
    const Path p = random_path(3000, 7);
    const OnCard k(p);
    Nufft nufft(n, k, tolerance, upsampling);
    const Values d = random_values(p.size(), 8), f = random_values(voxels(n), 9);
    const gpu::Buffer<cufftComplex> samples(d), image(f), out1(f.size()), out2(d.size());
    nufft.type1(samples.get(), out1.get());
    nufft.type2(image.get(), out2.get());
    CHECK(relative_error(out1.read(), direct_type1(p, wide(d), n)) < tolerance);
    CHECK(relative_error(out2.read(), direct_type2(p, wide(f), n)) < tolerance);
}

TEST_CASE("type 1 sums many points that share one bin") {  // more than one subproblem per bin
    const Shape n{10, 11, 12};
    Path p;
    std::mt19937 gen(3);
    std::uniform_real_distribution<float> u(0.0f, 0.02f);
    for (int m = 0; m < 5000; ++m) {
        p.k0.push_back(u(gen));
        p.k1.push_back(u(gen));
        p.k2.push_back(u(gen));
    }
    const OnCard k(p);
    const Values d = random_values(p.size(), 4);
    const gpu::Buffer<cufftComplex> samples(d), out(voxels(n));
    Nufft(n, k, 1e-5, 2.0).type1(samples.get(), out.get());
    CHECK(relative_error(out.read(), direct_type1(p, wide(d), n)) < 1e-5);
}

TEST_CASE("a NUFFT without samples gives zeros") {
    const Shape n{8, 9, 10};
    const OnCard k(Path{});
    gpu::Buffer<cufftComplex> out(random_values(voxels(n), 1));
    Nufft(n, k, 1e-3).type1(nullptr, out.get());
    for (auto v : out.read()) REQUIRE((v.x == 0 && v.y == 0));
}

TEST_CASE("the normal operator agrees with two direct sums") {
    // Odd, even and padded lengths. Unequal axes show a swapped index.
    const Shape n = GENERATE(Shape{16, 16, 16}, Shape{15, 20, 33}, Shape{37, 9, 18}, Shape{1, 40, 31});
    CAPTURE(n[0], n[1], n[2]);
    const int coils = 3;
    const Path p = random_path(400, 11);
    const OnCard k(p);
    std::vector<float> w(p.size());
    for (std::size_t m = 0; m < w.size(); ++m) w[m] = 0.1f + float(m % 17);
    const gpu::Buffer<float> weights(w);
    const Values x = random_values(voxels(n), 12), s = random_values(coils * voxels(n), 13);
    const gpu::Buffer<cufftComplex> gx(x), gs(s), gy(x.size());
    NormalOp op(n, k, weights.get(), 1e-5);
    op.apply(gx.get(), gs.get(), coils, gy.get());

    std::vector<Z> expected(x.size());
    for (int c = 0; c < coils; ++c) {
        std::vector<Z> sx(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) sx[i] = z(s[c * x.size() + i]) * z(x[i]);
        std::vector<Z> d = direct_type2(p, sx, n);
        for (std::size_t m = 0; m < d.size(); ++m) d[m] *= w[m];
        const std::vector<Z> back = direct_type1(p, d, n);
        for (std::size_t i = 0; i < x.size(); ++i)
            expected[i] += std::conj(z(s[c * x.size() + i])) * back[i];
    }
    CHECK(relative_error(gy.read(), expected) < 2e-5);
}

TEST_CASE("every supported FFT length convolves correctly on every axis") {
    const int length = GENERATE(Catch::Generators::from_range(supported_lengths()));
    const int axis = GENERATE(0, 1, 2);
    CAPTURE(length, axis);
    Shape n{5, 6, 7};
    n[axis] = length - length % 3;  // sometimes shorter than the FFT
    const Path p = random_path(40, 14);
    const OnCard k(p);
    const Values x = random_values(voxels(n), 15);
    const gpu::Buffer<cufftComplex> gx(x), gy(x.size());
    NormalOp op(n, k, nullptr, 1e-5);
    op.apply(gx.get(), nullptr, 1, gy.get());
    CHECK(relative_error(gy.read(), direct_type1(p, direct_type2(p, wide(x), n), n)) < 2e-5);
}

TEST_CASE("CG recovers an image from enough samples") {
    const Shape n{12, 14, 10};
    const int coils = 2;
    const Path p = random_path(20 * voxels(n), 21);
    const OnCard k(p);
    const Values x = random_values(voxels(n), 22), s = random_values(coils * x.size(), 23);
    const gpu::Buffer<cufftComplex> gs(s), truth(x), b(x.size()), out(x.size());
    NormalOp op(n, k, nullptr, 1e-5);
    op.apply(truth.get(), gs.get(), coils, b.get());
    const auto residual = conjugate_gradient(
        [&](const cufftComplex* in, cufftComplex* y) { op.apply(in, gs.get(), coils, y); },
        x.size(), b.get(), 0.0f, 60, out.get());
    CHECK(residual.back() < 1e-4);
    CHECK(relative_error(out.read(), wide(x)) < 1e-2);
}

TEST_CASE("wrong input is refused") {
    const OnCard k(random_path(10, 1));
    CHECK_THROWS_AS(Nufft({8, 8, 8}, k, 1e-3, 1.5), std::invalid_argument);
    CHECK_THROWS_AS(Nufft({8, 8, 8}, k, 1e-5, 1.25), std::invalid_argument);
    CHECK_THROWS_AS(Nufft({8, 0, 8}, k, 1e-3), std::invalid_argument);
    CHECK_THROWS_AS(supported_length(supported_lengths().back() + 1), std::invalid_argument);
    NormalOp op({8, 8, 8}, k, nullptr, 1e-3);
    CHECK_THROWS_AS(op.apply(nullptr, nullptr, 2, nullptr), std::invalid_argument);
}

TEST_CASE("CG with the scalars on the card takes the same steps") {
    const Shape n{12, 14, 10};
    const Path p = random_path(3 * voxels(n), 31);
    const OnCard k(p);
    const gpu::Buffer<cufftComplex> b(random_values(voxels(n), 32));
    gpu::Buffer<cufftComplex> expected(b.size()), x(b.size());
    NormalOp op(n, k, nullptr, 1e-5);
    const auto apply = [&](const cufftComplex* in, cufftComplex* out) { op.apply(in, nullptr, 1, out); };
    const float lambda = 50;
    conjugate_gradient(apply, b.size(), b.get(), lambda, 6, expected.get());
    x.zero();
    WarmStartCg cg(b.size(), 60);
    cg.solve(apply, b.get(), lambda, 6, x.get());
    CHECK(relative_error(x.read(), wide(expected.read())) < 1e-5);

    // From any start it goes to the same solution, and extra steps do no harm.
    // The start has about the size of the solution, because its rounding error stays in the result.
    Values other = random_values(b.size(), 33);
    for (auto& v : other) v = {v.x / float(p.size()), v.y / float(p.size())};
    x = gpu::Buffer<cufftComplex>(other);
    conjugate_gradient(apply, b.size(), b.get(), lambda, 60, expected.get());
    cg.solve(apply, b.get(), lambda, 60, x.get());
    CHECK(relative_error(x.read(), wide(expected.read())) < 1e-5);
}

TEST_CASE("the real-time window holds the newest batches and nothing else") {
    const Shape n = GENERATE(Shape{12, 9, 14}, Shape{1, 18, 21});
    const int coils = GENERATE(1, 3), window = 4;
    // Before, at and after the exchange of the sums; the last value is many windows later.
    const int batches = GENERATE(4, 7, 8, 9, 203);
    CAPTURE(n[0], coils, batches);
    const std::size_t v = voxels(n);
    const int batch = int(4 * v);
    const Values maps = random_values(coils * v, 41), old = random_values(v, 42), now = random_values(v, 43);
    RealTime::Settings s;
    s.n = n, s.coils = coils, s.batch = batch, s.window = window, s.iterations = 80, s.tolerance = 1e-4;
    RealTime engine(s, coils > 1 ? maps.data() : nullptr);

    Values samples(std::size_t(coils) * batch);
    for (int i = 0; i < batches; ++i) {
        // Only the last batches come from `now`. The others are ten times larger.
        const bool last = i >= batches - window;
        const Path p = random_path(batch, 50 + i);
        std::vector<float> w(batch);
        for (int m = 0; m < batch; ++m) w[m] = 0.5f + float(m % 5) / 5;
        if (last) {
            for (int c = 0; c < coils; ++c) {
                std::vector<Z> sx(v);
                for (std::size_t j = 0; j < v; ++j)
                    sx[j] = z(now[j]) * (coils > 1 ? z(maps[c * v + j]) : Z(1));
                const std::vector<Z> d = direct_type2(p, sx, n);
                for (int m = 0; m < batch; ++m)
                    samples[std::size_t(c) * batch + m] = {float(d[m].real()), float(d[m].imag())};
            }
        } else {
            samples = random_values(samples.size(), 90 + i);
            for (auto& a : samples) a = {500 * a.x, 500 * a.y};
        }
        engine.add({p.k0.data(), p.k1.data(), p.k2.data(), w.data(), samples.data()});
    }
    Values image(v);
    engine.reconstruct(image.data());
    CHECK(relative_error(image, wide(now)) < 2e-3);
}

TEST_CASE("the real-time sums do not drift in a long scan") {
    const Shape n{1, 16, 16};
    const int window = 4, batch = 1024, repeat = 8, batches = 24000;
    const std::size_t v = voxels(n);
    RealTime::Settings s;
    s.n = n, s.batch = batch, s.window = window, s.iterations = 40, s.tolerance = 1e-4;
    RealTime engine(s, nullptr);
    const Values now = random_values(v, 71);
    const std::vector<float> w(batch, 1.0f);
    std::vector<Path> paths;
    std::vector<Values> data;
    for (int i = 0; i < batches; ++i) {
        const bool last = i >= batches - window;
        if (i < repeat) {
            paths.push_back(random_path(batch, 60 + i));
            data.push_back(random_values(batch, 80 + i));
            for (auto& a : data.back()) a = {3000 * a.x, 3000 * a.y};
        }
        const Path& p = paths[i % repeat];
        Values d = data[i % repeat];
        if (last) {
            const std::vector<Z> exact = direct_type2(p, wide(now), n);
            for (int m = 0; m < batch; ++m) d[m] = {float(exact[m].real()), float(exact[m].imag())};
        }
        engine.add({p.k0.data(), p.k1.data(), p.k2.data(), w.data(), d.data()});
    }
    Values image(v);
    engine.reconstruct(image.data());
    CHECK(relative_error(image, wide(now)) < 1e-3);
}
