// Latency of reconstruction during the scan: new spokes in host memory -> image in host memory.
//
//   bench_stream <case> <method> [tolerance] [upsampling] [spread method] [frames] [CG iterations]
//
// case: volume64 | slab | volume128 (simulated, 3D golden-angle radial, an image that changes)
//       radial (measured phantom, $KLENS_CACHE/radial.problem from tools/mri_problem.py)
// method: klens | pair | padded. The last two use cuFINUFFT; see stream.h.
//
// The window is full before the timing starts. The error compares the last frame with the same CG
// steps from the same start image in double precision, with FINUFFT at 1e-12. Prints one CSV row.
#include "../args.h"
#include "memory.h"
#include "stream.h"
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <finufft.h>
#include <fstream>
#include <numbers>
#include <omp.h>
#include <random>

using C = cufftComplex;
using Z = std::complex<double>;
using klens::Shape;
using klens::voxels;
using klens::gpu::Buffer;

namespace {

constexpr double kPi = std::numbers::pi;

struct Scan {  // batches in host memory, in the order of the scan
    Shape n;
    int coils, batch, window;
    std::vector<C> maps;
    std::vector<std::vector<float>> k0, k1, k2, w;
    std::vector<std::vector<C>> samples;
    int count() const { return int(w.size()); }
    klens::RealTime::Batch at(int i) const {
        i %= count();
        return {k0[i].data(), k1[i].data(), k2[i].data(), w[i].data(), samples[i].data()};
    }
};

// 3D golden-angle radial scan (Chan et al., MRM 2009). Each spoke goes through the centre.
Scan simulate(Shape n, int coils, int readout, int spokes, int window, int batches) {
    Scan s;
    s.n = n, s.coils = coils, s.batch = spokes * readout, s.window = window;
    const std::size_t v = voxels(s.n);
    std::vector<C> fixed(v), changing(v);
    s.maps.resize(v * coils);
#pragma omp parallel for
    for (std::size_t at = 0; at < v; ++at) {
        const double x = 2.0 * double(at / n[2] / n[1]) / n[0] - 1,
                     y = 2.0 * double(at / n[2] % n[1]) / n[1] - 1, z = 2.0 * double(at % n[2]) / n[2] - 1;
        const auto inside = [&](double cx, double cy, double cz, double a, double b, double c) {
            return std::pow((x - cx) / a, 2) + std::pow((y - cy) / b, 2) + std::pow((z - cz) / c, 2) < 1;
        };
        double f = 0;
        if (inside(0, 0, 0, 0.8, 0.75, 0.8)) f += 1;
        if (inside(0.2, 0, -0.3, 0.3, 0.3, 0.25)) f -= 0.6;
        for (int i = 0; i < 5; ++i)
            if (inside(-0.4 + 0.2 * i, 0.1, 0.4, 0.02 * (i + 2), 0.06, 0.05)) f += 0.8;
        fixed[at] = {float(f), float(0.2 * f * x)};
        changing[at] = {inside(-0.2, 0.2, 0, 0.25, 0.2, 0.3) ? 1.0f : 0.0f, 0};
        for (int c = 0; c < coils; ++c) {
            const double a = 2 * kPi * c / coils;
            const double d = std::pow(x - 1.2 * std::cos(a), 2) + std::pow(z - 1.2 * std::sin(a), 2);
            const double g = coils == 1 ? 1 : std::exp(-0.4 * d), phase = coils == 1 ? 0 : a + 0.5 * x;
            s.maps[c * v + at] = {float(g * std::cos(phase)), float(g * std::sin(phase))};
        }
    }
    std::mt19937 gen(3);
    std::normal_distribution<float> noise;
    Buffer<C> image(v), d(s.batch);
    for (int b = 0; b < batches; ++b) {
        std::vector<float> k[3], w(s.batch);
        for (auto& a : k) a.resize(s.batch);
        for (int i = 0; i < s.batch; ++i) {
            const long spoke = long(b) * spokes + i / readout;
            const double z = std::fmod(double(spoke) * 0.4656, 1.0);
            const double a = 2 * kPi * std::fmod(double(spoke) * 0.6823, 1.0), q = std::sqrt(1 - z * z);
            const double r = (i % readout - readout / 2 + 0.5) / readout;
            k[0][i] = float(r * q * std::cos(a));
            k[1][i] = float(r * q * std::sin(a));
            k[2][i] = float(r * z);
            w[i] = float(4 * r * r);
        }
        const Buffer<float> k0(k[0]), k1(k[1]), k2(k[2]);
        klens::Nufft nufft(s.n, {k0.get(), k1.get(), k2.get(), std::size_t(s.batch)}, 1e-5, 2.0);
        std::vector<C> samples;
        const float level = float(0.5 + 0.5 * std::sin(2 * kPi * b / (1.5 * window)));
        for (int c = 0; c < coils; ++c) {
            std::vector<C> x(v);
            for (std::size_t i = 0; i < v; ++i) {
                const C m = s.maps[c * v + i];
                const float re = fixed[i].x + level * changing[i].x, im = fixed[i].y;
                x[i] = {re * m.x - im * m.y, re * m.y + im * m.x};
            }
            image = Buffer<C>(x);
            nufft.type2(image.get(), d.get());
            for (C value : d.read()) {
                const float sigma = 0.3f * float(std::sqrt(double(v)) / 100);
                samples.push_back({value.x + sigma * noise(gen), value.y + sigma * noise(gen)});
            }
        }
        s.k0.push_back(k[0]), s.k1.push_back(k[1]), s.k2.push_back(k[2]);
        s.w.push_back(w), s.samples.push_back(samples);
    }
    return s;
}

Scan measured(const std::string& name, int readout, int spokes, int window) {
    const char* dir = std::getenv("KLENS_CACHE");
    if (!dir) throw std::runtime_error("set KLENS_CACHE to the directory of the problem file");
    std::ifstream in(std::string(dir) + "/" + name + ".problem", std::ios::binary);
    std::array<std::int64_t, 5> h{};
    in.read(reinterpret_cast<char*>(h.data()), sizeof h);
    const auto read = [&](auto& v) {
        in.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(v[0])));
        if (!in) throw std::runtime_error("cannot read the problem " + name);
    };
    Scan s;
    s.n = {int(h[0]), int(h[1]), int(h[2])};
    s.coils = int(h[3]), s.batch = readout * spokes, s.window = window;
    const std::size_t m = h[4], v = voxels(s.n);
    std::vector<float> k[3], skipped(m);
    for (auto& a : k) a.resize(m), read(a);
    read(skipped);  // the weights of the whole scan
    s.maps.resize(v * s.coils);
    read(s.maps);
    std::vector<C> x(v), d(m * s.coils);
    read(x);
    read(d);
    for (std::size_t from = 0; from + s.batch <= m; from += s.batch) {
        const auto part = [&](const auto& a, std::size_t at) {
            return std::vector(a.begin() + at, a.begin() + at + s.batch);
        };
        s.k0.push_back(part(k[0], from));
        s.k1.push_back(part(k[1], from));
        s.k2.push_back(part(k[2], from));
        std::vector<float> w(s.batch);
        for (int i = 0; i < s.batch; ++i) w[i] = 2 * std::hypot(k[1][from + i], k[2][from + i]);
        s.w.push_back(w);
        std::vector<C> samples;
        for (int c = 0; c < s.coils; ++c)
            samples.insert(samples.end(), d.begin() + c * m + from, d.begin() + c * m + from + s.batch);
        s.samples.push_back(samples);
    }
    return s;
}

// The CG steps of the frame that ends with batch `last`, in double precision.
std::vector<Z> exact_frame(const Scan& s, int last, int iterations, const std::vector<C>& start) {
    const std::size_t v = voxels(s.n), m = std::size_t(s.window) * s.batch;
    std::vector<double> kx, ky, kz, w;
    std::vector<std::vector<Z>> d(s.coils);
    for (int b = last - s.window + 1; b <= last; ++b) {
        const auto batch = s.at(b);
        for (int i = 0; i < s.batch; ++i) {
            kx.push_back(2 * kPi * batch.k2[i]);
            ky.push_back(2 * kPi * batch.k1[i]);
            kz.push_back(2 * kPi * batch.k0[i]);
            w.push_back(batch.weights[i]);
            for (int c = 0; c < s.coils; ++c) {
                const C a = batch.samples[std::size_t(c) * s.batch + i];
                d[c].push_back(double(batch.weights[i]) * Z(a.x, a.y));
            }
        }
    }
    finufft_opts o;
    finufft_default_opts(&o);
    o.nthreads = omp_get_max_threads();
    std::vector<Z> image(v), samples(m);
    const auto type1 = [&](std::vector<Z>& in) {
        const int e = s.n[0] == 1 ? finufft2d1(m, kx.data(), ky.data(), in.data(), 1, 1e-12, s.n[2], s.n[1],
                                               image.data(), &o)
                                  : finufft3d1(m, kx.data(), ky.data(), kz.data(), in.data(), 1, 1e-12,
                                               s.n[2], s.n[1], s.n[0], image.data(), &o);
        if (e > 1) throw std::runtime_error("FINUFFT type 1");
    };
    const auto map = [&](int c, std::size_t i) {
        const C a = s.maps[c * v + i];
        return Z(a.x, a.y);
    };
    const auto normal = [&](const std::vector<Z>& x) {
        std::vector<Z> y(v);
        for (int c = 0; c < s.coils; ++c) {
            for (std::size_t i = 0; i < v; ++i) image[i] = map(c, i) * x[i];
            const int e = s.n[0] == 1 ? finufft2d2(m, kx.data(), ky.data(), samples.data(), -1, 1e-12,
                                                   s.n[2], s.n[1], image.data(), &o)
                                      : finufft3d2(m, kx.data(), ky.data(), kz.data(), samples.data(), -1,
                                                   1e-12, s.n[2], s.n[1], s.n[0], image.data(), &o);
            if (e > 1) throw std::runtime_error("FINUFFT type 2");
            for (std::size_t i = 0; i < m; ++i) samples[i] *= w[i];
            type1(samples);
            for (std::size_t i = 0; i < v; ++i) y[i] += std::conj(map(c, i)) * image[i];
        }
        return y;
    };
    std::vector<Z> x(v), b(v);
    for (std::size_t i = 0; i < v; ++i) x[i] = Z(start[i].x, start[i].y);
    for (int c = 0; c < s.coils; ++c) {
        type1(d[c]);
        for (std::size_t i = 0; i < v; ++i) b[i] += std::conj(map(c, i)) * image[i];
    }
    std::vector<Z> r = normal(x);
    double rr = 0;
    for (std::size_t i = 0; i < v; ++i) r[i] = b[i] - r[i], rr += std::norm(r[i]);
    std::vector<Z> p = r;
    for (int step = 0; step < iterations; ++step) {
        const std::vector<Z> q = normal(p);
        double pq = 0, next = 0;
        for (std::size_t i = 0; i < v; ++i) pq += (std::conj(p[i]) * q[i]).real();
        const double a = rr / pq;
        for (std::size_t i = 0; i < v; ++i) {
            x[i] += a * p[i];
            r[i] -= a * q[i];
            next += std::norm(r[i]);
        }
        for (std::size_t i = 0; i < v; ++i) p[i] = r[i] + next / rr * p[i];
        rr = next;
    }
    return x;
}

double difference(const std::vector<C>& a, const std::vector<Z>& b) {
    double e = 0, r = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        e += std::norm(Z(a[i].x, a[i].y) - b[i]);
        r += std::norm(b[i]);
    }
    return std::sqrt(e / r);
}

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 3) throw std::invalid_argument("usage: bench_stream <case> <method> [settings]");
    const std::string name = argv[1], method = argv[2];
    StreamSettings s;
    StreamOptions o;
    if (argc > 3) s.tolerance = std::atof(argv[3]);
    if (argc > 4) o.upsampling = std::atof(argv[4]);
    if (argc > 5) o.spread_method = std::atoi(argv[5]);
    const int frames = argc > 6 ? positive_int(argv[6]) : 300;
    if (argc > 7) s.iterations = positive_int(argv[7]);

    // The simulated scans repeat after three windows, and the measured scan after its 55 batches.
    const Scan scan = name == "volume64"    ? simulate({64, 64, 64}, 1, 128, 16, 128, 384)
                      : name == "slab"      ? simulate({128, 128, 64}, 1, 256, 32, 128, 384)
                      : name == "volume128" ? simulate({128, 128, 128}, 4, 256, 32, 128, 384)
                      : name == "radial"    ? measured("radial", 256, 8, 18)
                                            : throw std::invalid_argument("no such case: " + name);
    s.n = scan.n, s.coils = scan.coils, s.batch = scan.batch, s.window = scan.window;
    std::vector<C> image(voxels(s.n)), before;

    MemoryWatch memory;
    auto t = Clock::now();
    const std::unique_ptr<Stream> stream =
        method == "klens"    ? make_klens_stream(s, scan.maps.data())
        : method == "pair"   ? make_pair_stream(s, scan.maps.data(), o)
        : method == "padded" ? make_padded_stream(s, scan.maps.data(), o)
                             : throw std::invalid_argument("no such method: " + method);
    const double setup = ms_since(t);
    int next = 0;
    // KLENS_SKIP=<batches>: a long scan before the timing, to find a drift of the sums.
    const int skip = std::getenv("KLENS_SKIP") ? positive_int(std::getenv("KLENS_SKIP")) : 0;
    while (next < s.window + skip) stream->add(scan.at(next++));
    for (int i = 0; i < 5; ++i) stream->reconstruct(image.data());  // warm-up
    std::vector<double> ms;
    for (int f = 0; f < frames; ++f) {
        if (f == frames - 1) before = image;
        const auto batch = scan.at(next++);
        t = Clock::now();
        stream->add(batch);
        stream->reconstruct(image.data());
        ms.push_back(ms_since(t));
    }
    const double peak = memory.peak_mib();
    if (const char* path = std::getenv("KLENS_IMAGE"))
        std::ofstream(path, std::ios::binary)
            .write(reinterpret_cast<const char*>(image.data()), std::streamsize(image.size() * sizeof(C)));
    const double error = difference(image, exact_frame(scan, next - 1, s.iterations, before));
    std::sort(ms.begin(), ms.end());
    const auto rank = [&](double q) { return ms[std::size_t(q * double(ms.size() - 1))]; };
    std::printf("%s,%s,%g,%g,%d,%d,%d,%.3f,%.3f,%.3f,%.1f,%.0f,%.2e\n", name.c_str(), method.c_str(),
                s.tolerance, o.upsampling, o.spread_method, s.iterations, frames, rank(0.5), rank(0.99),
                ms.back(), setup, peak, error);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
}
