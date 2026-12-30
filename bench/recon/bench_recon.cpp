// Times one A^H W A over all coils, and compares the result with FINUFFT in double precision.
//
//   bench_recon <case> <method> [tolerance] [upsampling] [spread method, or the
//               VkFFT axes] [batch] [runs]
//               [CG iterations]
//
// case: large | small, or large/8 for every 8th spoke
//       or @name for measured samples, from the file that tools/mri_problem.py writes
//      method: reference | types | klens | pair | cufft | vkfft
// With KLENS_BART=<directory> it writes the problem as BART files and stops.
// `reference` writes the exact result to $KLENS_CACHE/<case>.ref, and the others read it.
// The image error is the difference from the phantom, or from the image in $KLENS_TRUTH.
// With CG iterations it also times a full reconstruction: right-hand side, set-up and CG, with the
// samples in host memory at the start.
// Prints one CSV row. Each method runs in its own process, so that the peak memory is its own.
#include "../args.h"
#include "memory.h"
#include "methods.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <finufft.h>
#include <fstream>
#include <numbers>
#include <omp.h>
#include <random>

using C = cufftComplex;
using klens::Shape;
using klens::voxels;
using klens::gpu::Buffer;
using klens::gpu::check;

namespace {

constexpr double kPi = std::numbers::pi;

// Directions spread evenly over the sphere (golden angle spiral).
std::array<double, 3> direction(int i, int count) {
    const double z = 1 - (2 * i + 1.0) / count, r = std::sqrt(1 - z * z);
    const double a = i * kPi * (3 - std::sqrt(5.0));
    return {r * std::cos(a), r * std::sin(a), z};
}

// Smooth coil maps and an image of ellipsoids. The operator is linear, so the timing does not
// depend on the values. They set only the error that we measure.
void add_images(Problem& p) {
    const std::size_t n = voxels(p.n);
    p.x.resize(n);
    p.maps.resize(n * p.coils);
#pragma omp parallel for
    for (int i0 = 0; i0 < p.n[0]; ++i0)
        for (int i1 = 0; i1 < p.n[1]; ++i1)
            for (int i2 = 0; i2 < p.n[2]; ++i2) {
                const std::size_t at = (std::size_t(i0) * p.n[1] + i1) * p.n[2] + i2;
                const double x = 2.0 * i0 / p.n[0] - 1, y = 2.0 * i1 / p.n[1] - 1,
                             z = 2.0 * i2 / p.n[2] - 1;
                double v = 0;
                const auto inside = [&](double cx, double cy, double cz, double a, double b,
                                        double c) {
                    return std::pow((x - cx) / a, 2) + std::pow((y - cy) / b, 2) +
                               std::pow((z - cz) / c, 2) < 1;
                };
                if (inside(0, 0, 0, 0.9, 0.8, 0.85)) v += 1.0;
                if (inside(0.1, 0, -0.4, 0.6, 0.6, 0.3)) v -= 0.7;
                if (inside(0.1, 0, 0.4, 0.6, 0.6, 0.3)) v -= 0.6;
                for (int s = 0; s < 6; ++s)
                    if (inside(-0.5 + 0.2 * s, 0.1, 0.4, 0.02 * (s + 1), 0.05, 0.03)) v += 0.8;
                p.x[at] = {float(v * std::cos(0.8 * x)), float(v * std::sin(0.8 * x))};
                for (int c = 0; c < p.coils; ++c) {
                    const double a = 2 * kPi * c / p.coils;
                    const double d = std::pow(x - 1.2 * std::cos(a), 2) + std::pow(y - 0.5, 2) * 0.3 +
                                     std::pow(z - 1.2 * std::sin(a), 2);
                    const double g = std::exp(-0.5 * d), f = a + 0.7 * x * std::cos(a) + 0.5 * z;
                    p.maps[c * n + at] = {float(g * std::cos(f)), float(g * std::sin(f))};
                }
            }
}

// A file with measured samples, written by tools/mri_problem.py.
Problem read_problem(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::array<std::int64_t, 5> h{};  // n0, n1, n2, coils, samples
    in.read(reinterpret_cast<char*>(h.data()), sizeof h);
    if (!in) throw std::runtime_error("cannot read " + path);
    Problem p;
    p.n = {int(h[0]), int(h[1]), int(h[2])};
    p.coils = int(h[3]);
    const auto read = [&](auto& v, std::size_t count) {
        v.resize(count);
        in.read(reinterpret_cast<char*>(v.data()), std::streamsize(count * sizeof(v[0])));
    };
    const std::size_t m = h[4], n = voxels(p.n);
    for (auto* v : {&p.k0, &p.k1, &p.k2, &p.weights}) read(*v, m);
    read(p.maps, n * p.coils);
    read(p.x, n);
    read(p.samples, m * p.coils);
    if (!in) throw std::runtime_error("short file: " + path);
    return p;
}

// "large/8" keeps every 8th spoke. "@name" reads $KLENS_CACHE/name.problem.
Problem make_problem(const std::string& full) {
    if (full[0] == '@') {
        const char* dir = std::getenv("KLENS_CACHE");
        if (!dir) throw std::runtime_error("set KLENS_CACHE to the directory of the problem file");
        return read_problem(std::string(dir) + "/" + full.substr(1) + ".problem");
    }
    const std::size_t slash = full.find('/');
    const std::string name = full.substr(0, slash);
    const int keep = slash == std::string::npos ? 1 : positive_int(full.c_str() + slash + 1);
    Problem p;
    int spokes, samples;
    if (name == "large") p.n = {256, 256, 256}, p.coils = 8, spokes = 80000, samples = 512;
    else if (name == "small") p.n = {64, 60, 72}, p.coils = 4, spokes = 2000, samples = 100;
    else throw std::invalid_argument("no such case: " + name);
    spokes /= keep;
    const std::size_t count = std::size_t(spokes) * samples;
    p.k0.resize(count);
    p.k1.resize(count);
    p.k2.resize(count);
    p.weights.resize(count);
#pragma omp parallel for
    for (int s = 0; s < spokes; ++s) {
        const auto d = direction(s, spokes);
        for (int i = 0; i < samples; ++i) {
            const double r = 0.4999 * i / (samples - 1);  // centre-out readout
            const std::size_t m = std::size_t(s) * samples + i;
            p.k0[m] = float(r * d[0]);
            p.k1[m] = float(r * d[1]);
            p.k2[m] = float(r * d[2]);
            p.weights[m] = float((r * r + 1e-7) * 4);  // density compensation of a 3D radial scan
        }
    }
    add_images(p);
    return p;
}

std::string reference_path(const std::string& name) {
    const char* dir = std::getenv("KLENS_CACHE");
    if (!dir) throw std::runtime_error("set KLENS_CACHE to a directory for the reference");
    std::string file = name + ".ref";
    std::replace(file.begin(), file.end(), '/', '-');
    return std::string(dir) + "/" + file;
}

void write_reference(const std::string& name, const Problem& p) {
    using Z = std::complex<double>;
    const std::size_t n = voxels(p.n), m = p.k0.size();
    std::vector<double> kx(m), ky(m), kz(m);
    for (std::size_t i = 0; i < m; ++i) {
        kx[i] = 2 * kPi * p.k2[i];
        ky[i] = 2 * kPi * p.k1[i];
        kz[i] = 2 * kPi * p.k0[i];
    }
    std::vector<Z> image(n), sum(n), samples(m);
    finufft_opts o;
    finufft_default_opts(&o);
    o.nthreads = omp_get_max_threads();
    for (int c = 0; c < p.coils; ++c) {
        const C* map = p.maps.data() + c * n;
        for (std::size_t i = 0; i < n; ++i)
            image[i] = Z(map[i].x, map[i].y) * Z(p.x[i].x, p.x[i].y);
        if (finufft3d2(m, kx.data(), ky.data(), kz.data(), samples.data(), -1, 1e-12, p.n[2], p.n[1],
                       p.n[0], image.data(), &o) > 1)
            throw std::runtime_error("finufft3d2");
        for (std::size_t i = 0; i < m; ++i) samples[i] *= double(p.weights[i]);
        if (finufft3d1(m, kx.data(), ky.data(), kz.data(), samples.data(), 1, 1e-12, p.n[2], p.n[1],
                       p.n[0], image.data(), &o) > 1)
            throw std::runtime_error("finufft3d1");
        for (std::size_t i = 0; i < n; ++i) sum[i] += std::conj(Z(map[i].x, map[i].y)) * image[i];
        std::fprintf(stderr, "reference: coil %d of %d\n", c + 1, p.coils);
    }
    std::ofstream(reference_path(name), std::ios::binary)
        .write(reinterpret_cast<const char*>(sum.data()), std::streamsize(n * sizeof(Z)));
}

double error_against_reference(const std::string& name, const std::vector<C>& y) {
    std::vector<std::complex<double>> ref(y.size());
    std::ifstream in(reference_path(name), std::ios::binary);
    in.read(reinterpret_cast<char*>(ref.data()), std::streamsize(ref.size() * sizeof(ref[0])));
    if (!in) return NAN;
    double e = 0, r = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        e += std::norm(std::complex<double>(y[i].x, y[i].y) - ref[i]);
        r += std::norm(ref[i]);
    }
    return std::sqrt(e / r);
}

// The same problem as BART files (.cfl and .hdr), for `bart pics`.
void export_bart(const std::string& dir, const Problem& p, int samples) {
    const auto write = [&](const char* name, std::vector<std::size_t> dims, const std::vector<C>& v) {
        std::ofstream(dir + "/" + name + ".cfl", std::ios::binary)
            .write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(C)));
        std::ofstream hdr(dir + "/" + name + ".hdr");
        hdr << "# Dimensions\n";
        dims.resize(16, 1);
        for (std::size_t d : dims) hdr << d << ' ';
        hdr << '\n';
    };
    const std::size_t m = p.k0.size(), s = samples, spokes = m / s;
    const auto [n0, n1, n2] = p.n;
    std::vector<C> traj(3 * m), pattern(m);
    for (std::size_t i = 0; i < m; ++i) {  // BART wants cycles per field of view, axis 2 first
        traj[3 * i] = {p.k2[i] * n2, 0};
        traj[3 * i + 1] = {p.k1[i] * n1, 0};
        traj[3 * i + 2] = {p.k0[i] * n0, 0};
        pattern[i] = {std::sqrt(p.weights[i]), 0};
    }
    write("traj", {3, s, spokes}, traj);
    write("pattern", {1, s, spokes}, pattern);
    write("ksp", {1, s, spokes, std::size_t(p.coils)}, p.samples);
    write("sens", {std::size_t(n2), std::size_t(n1), std::size_t(n0), std::size_t(p.coils)}, p.maps);
}

double seconds_since(std::chrono::steady_clock::time_point t);

// One type 1 and one type 2 transform against cuFINUFFT, for one coil without a map.
void compare_types(const std::string& name, const Problem& p, int runs) {
    using Z = std::complex<double>;
    const std::size_t n = voxels(p.n), m = p.k0.size();
    std::vector<double> kx(m), ky(m), kz(m);
    for (std::size_t i = 0; i < m; ++i) {
        kx[i] = 2 * kPi * p.k2[i];
        ky[i] = 2 * kPi * p.k1[i];
        kz[i] = 2 * kPi * p.k0[i];
    }
    std::vector<Z> f(n), d(m), back(n);
    for (std::size_t i = 0; i < n; ++i) f[i] = Z(p.x[i].x, p.x[i].y);
    finufft_opts o;
    finufft_default_opts(&o);
    o.nthreads = omp_get_max_threads();
    finufft3d2(m, kx.data(), ky.data(), kz.data(), d.data(), -1, 1e-12, p.n[2], p.n[1], p.n[0],
               f.data(), &o);
    std::vector<C> strengths(m);
    for (std::size_t i = 0; i < m; ++i) {
        strengths[i] = {float(d[i].real() * p.weights[i]), float(d[i].imag() * p.weights[i])};
    }
    std::vector<Z> exact(m);
    for (std::size_t i = 0; i < m; ++i) exact[i] = Z(strengths[i].x, strengths[i].y);
    finufft3d1(m, kx.data(), ky.data(), kz.data(), exact.data(), 1, 1e-12, p.n[2], p.n[1], p.n[0],
               back.data(), &o);
    const auto error = [](const std::vector<C>& a, const std::vector<Z>& b) {
        double e = 0, r = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            e += std::norm(Z(a[i].x, a[i].y) - b[i]);
            r += std::norm(b[i]);
        }
        return std::sqrt(e / r);
    };
    const Buffer<C> image(p.x), samples(strengths);
    Buffer<C> out1(n), out2(m);
    const auto report = [&](const char* library, const Settings& s, double setup, const auto& t1,
                            const auto& t2) {
        const auto time = [&](const auto& f) {
            std::vector<double> ms;
            for (int i = 0; i <= runs; ++i) {
                const auto t = std::chrono::steady_clock::now();
                f();
                check(cudaDeviceSynchronize(), "transform");
                if (i) ms.push_back(1e3 * seconds_since(t));
            }
            return median(ms);
        };
        const double a = time(t1), b = time(t2);
        std::printf("%s,%s,%g,%g,%d,%d,%.1f,%.2f,%.2f,%.2e,%.2e\n", name.c_str(), library, s.tolerance,
                    s.upsampling, s.spread_method, runs, 1e3 * setup, a, b, error(out1.read(), back),
                    error(out2.read(), d));
        std::fflush(stdout);
    };
    std::printf("case,library,tolerance,upsampling,spread_method,runs,setup_ms,type1_ms,type2_ms,"
                "type1_error,type2_error\n");
    for (const double up : {1.25, 2.0})
        for (const double tolerance : {1e-2, 1e-3, 1e-4}) {
            Settings s;
            s.tolerance = tolerance;
            s.upsampling = up;
            {
                const auto t = std::chrono::steady_clock::now();
                std::unique_ptr<klens::Nufft> nufft;
                {
                    const Buffer<float> k0(p.k0), k1(p.k1), k2(p.k2);
                    nufft = std::make_unique<klens::Nufft>(
                        p.n, klens::Trajectory{k0.get(), k1.get(), k2.get(), m}, tolerance, up);
                }
                report("klens", s, seconds_since(t), [&] { nufft->type1(samples.get(), out1.get()); },
                       [&] { nufft->type2(image.get(), out2.get()); });
            }
            for (int method : {2, 3}) {
                s.spread_method = method;
                const auto t = std::chrono::steady_clock::now();
                const auto pair = make_cufinufft_types(p, s);
                report("cufinufft", s, seconds_since(t), [&] { pair->type1(samples.get(), out1.get()); },
                       [&] { pair->type2(image.get(), out2.get()); });
            }
        }
}

double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 3) throw std::invalid_argument("usage: bench_recon <case> <method> [settings]");
    const std::string name = argv[1], method = argv[2];
    Settings s;
    if (argc > 3) s.tolerance = std::atof(argv[3]);
    if (argc > 4) s.upsampling = std::atof(argv[4]);
    int& choice = method == "vkfft" ? s.zero_pad_axes : s.spread_method;
    if (argc > 5) choice = std::atoi(argv[5]);
    if (argc > 6) s.batch = positive_int(argv[6]);
    const int runs = argc > 7 ? positive_int(argv[7]) : 7;
    const int iterations = argc > 8 ? positive_int(argv[8]) : 0;
    Problem p = make_problem(name);
    if (method == "reference") {
        write_reference(name, p);
        return 0;
    }

    check(cudaFree(nullptr), "context");
    if (method == "types") {
        compare_types(name, p, runs);
        return 0;
    }
    if (iterations && p.samples.empty()) {
        simulate_samples(p);
        // Complex Gaussian noise. The centre of k-space sets the RMS, so this fraction is small.
        const double noise = std::getenv("KLENS_NOISE") ? std::atof(std::getenv("KLENS_NOISE")) : 1e-3;
        double power = 0;
        for (const C& d : p.samples) power += double(d.x) * d.x + double(d.y) * d.y;
        const float sigma = float(noise * std::sqrt(power / double(p.samples.size()) / 2));
        std::mt19937 gen(5);
        std::normal_distribution<float> g(0, sigma);
        for (C& d : p.samples) d = {d.x + g(gen), d.y + g(gen)};
        if (const char* dir = std::getenv("KLENS_BART")) {
            export_bart(dir, p, name == "large" ? 512 : 100);
            return 0;
        }
    }
    MemoryWatch memory;
    const Buffer<C> x(p.x), maps(p.maps);
    Buffer<C> y(p.x.size());
    const double inputs_mib = memory.peak_mib();
    const auto start = std::chrono::steady_clock::now();
    const auto make = method == "klens"   ? make_klens
                      : method == "pair"  ? make_cufinufft_pair
                      : method == "cufft" ? make_padded_cufft
                      : method == "vkfft" ? make_padded_vkfft
                                          : throw std::invalid_argument("no such method: " + method);
    Buffer<C> b(iterations ? p.x.size() : 0);
    if (iterations) (method == "klens" ? adjoint_klens : adjoint_cufinufft)(p, s, maps.get(), b.get());
    const double rhs = seconds_since(start);
    const std::unique_ptr<Method> op = make(p, s);
    check(cudaDeviceSynchronize(), "set-up");
    const double setup = seconds_since(start) - rhs;
    double total = 0, image_error = 0;
    if (iterations) {
        klens::conjugate_gradient([&](const C* in, C* out) { op->apply(in, maps.get(), out); },
                                  p.x.size(), b.get(), 0.0f, iterations, y.get());
        check(cudaDeviceSynchronize(), "CG");
        total = seconds_since(start);
        const std::vector<C> image = y.read();
        if (const char* path = std::getenv("KLENS_IMAGE"))
            std::ofstream(path, std::ios::binary)
                .write(reinterpret_cast<const char*>(image.data()), std::streamsize(image.size() * sizeof(C)));
        std::vector<C> truth = p.x;
        if (const char* path = std::getenv("KLENS_TRUTH")) {
            std::ifstream in(path, std::ios::binary);
            in.read(reinterpret_cast<char*>(truth.data()), std::streamsize(truth.size() * sizeof(C)));
            if (!in) throw std::runtime_error("cannot read the image in KLENS_TRUTH");
        }
        double e = 0, r = 0;
        for (std::size_t i = 0; i < image.size(); ++i) {
            e += std::pow(image[i].x - truth[i].x, 2) + std::pow(image[i].y - truth[i].y, 2);
            r += std::pow(truth[i].x, 2) + std::pow(truth[i].y, 2);
        }
        image_error = std::sqrt(e / r);
    }

    std::vector<double> ms;
    op->apply(x.get(), maps.get(), y.get());  // first run not counted
    check(cudaDeviceSynchronize(), "apply");
    for (int i = 0; i < runs; ++i) {
        const auto t = std::chrono::steady_clock::now();
        op->apply(x.get(), maps.get(), y.get());
        check(cudaDeviceSynchronize(), "apply");
        ms.push_back(1e3 * seconds_since(t));
    }
    const auto [lo, hi] = std::minmax_element(ms.begin(), ms.end());
    std::printf("%s,%s,%g,%g,%d,%d,%d,%.2f,%.2f,%.2f,%.3f,%.0f,%.0f,%.2e,%.3f,%d,%.3f,%.5f\n", name.c_str(),
                method.c_str(), s.tolerance, s.upsampling, choice, s.batch, runs,
                median(ms), *lo, *hi, setup, memory.peak_mib(), inputs_mib,
                error_against_reference(name, y.read()), rhs, iterations, total,
                image_error);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
}
