// Baselines with cuFINUFFT and cuFFT.
#include "coils.cuh"
#include "methods.h"
#include <cufinufft.h>
#include <numbers>

using C = cufftComplex;
using klens::Shape;
using klens::voxels;
using klens::gpu::Buffer;
using klens::gpu::check;

namespace {

constexpr float kTwoPi = 2 * std::numbers::pi_v<float>;

void check_fi(int e, const char* what) {
    if (e) throw std::runtime_error(std::string(what) + ": cuFINUFFT error " + std::to_string(e));
}

struct Points {  // cuFINUFFT wants radians
    Buffer<float> x, y, z;
    explicit Points(const Problem& p) : x(radians(p.k2)), y(radians(p.k1)), z(radians(p.k0)) {}
    static std::vector<float> radians(std::vector<float> k) {
        for (float& v : k) v *= kTwoPi;
        return k;
    }
};

class Plan {
public:
    Plan(int type, Shape n, const Points& pts, const Settings& s, int batch) {
        cufinufft_opts o;
        cufinufft_default_opts(&o);
        o.upsampfac = s.upsampling;
        if (type == 1) o.gpu_method = s.spread_method;
        const int64_t modes[3] = {n[2], n[1], n[0]};
        check_fi(cufinufftf_makeplan(type, n[0] == 1 ? 2 : 3, modes, type == 1 ? 1 : -1, batch, float(s.tolerance),
                                     &plan_, &o), "makeplan");
        check_fi(cufinufftf_setpts(plan_, int64_t(pts.x.size()), pts.x.get(), pts.y.get(),
                                   n[0] == 1 ? nullptr : pts.z.get(), 0, nullptr, nullptr, nullptr), "setpts");
    }
    ~Plan() { cufinufftf_destroy(plan_); }
    void run(C* samples, C* image) { check_fi(cufinufftf_execute(plan_, samples, image), "execute"); }

private:
    cufinufftf_plan plan_{};
};

class Pair : public Method {
public:
    Pair(const Problem& p, const Settings& s)
        : n_(p.n), coils_(p.coils), batch_(s.batch), points_(p), weights_(p.weights),
          forward_(2, p.n, points_, s, s.batch), adjoint_(1, p.n, points_, s, s.batch),
          images_(voxels(p.n) * s.batch), samples_(p.k0.size() * s.batch) {
        if (coils_ % batch_) throw std::invalid_argument("the batch must divide the coils");
    }
    void apply(const C* x, const C* maps, C* y) override {
        const std::size_t n = voxels(n_), m = weights_.size();
        check(cudaMemsetAsync(y, 0, n * sizeof(C)), "memset");
        for (int c = 0; c < coils_; c += batch_) {
            const C* map = maps + c * n;
            times_map<<<blocks_for(n * batch_), 256>>>(x, map, n, batch_, images_.get());
            forward_.run(samples_.get(), images_.get());
            times_real<<<blocks_for(m * batch_), 256>>>(samples_.get(), weights_.get(), m, batch_);
            adjoint_.run(samples_.get(), images_.get());
            add_conj_map<<<blocks_for(n), 256>>>(images_.get(), map, n, batch_, y);
        }
    }

private:
    Shape n_;
    int coils_, batch_;
    Points points_;
    Buffer<float> weights_;
    Plan forward_, adjoint_;
    Buffer<C> images_, samples_;
};

struct Size {
    int n[3], l[3];
    explicit Size(Padded g) : n{g.n[0], g.n[1], g.n[2]}, l{g.l[0], g.l[1], g.l[2]} {}
};

__global__ void shifted_weights(const float* x, const float* y, const float* z, const float* w,
                                std::size_t count, float s0, float s1, float s2, C* out) {
    const std::size_t m = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= count) return;
    // Double precision here, so that the set-up of the baseline has no avoidable error.
    const double a = double(z[m]) * s0 + double(y[m]) * s1 + double(x[m]) * s2;
    double s, c;
    sincos(a, &s, &c);
    out[m] = {float(w[m] * c), float(w[m] * s)};
}

__global__ void place_octant(const C* in, Size g, int o0, int o1, int o2, C* grid) {
    const std::size_t at = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= std::size_t(g.n[0]) * g.n[1] * g.n[2]) return;
    const int i2 = at % g.n[2], i1 = at / g.n[2] % g.n[1], i0 = at / g.n[2] / g.n[1];
    // A lag of exactly -n is not used, and it could fall on another lag.
    if ((o0 && i0 == 0) || (o1 && i1 == 0) || (o2 && i2 == 0)) return;
    const int j0 = o0 ? g.l[0] - g.n[0] + i0 : i0, j1 = o1 ? g.l[1] - g.n[1] + i1 : i1,
              j2 = o2 ? g.l[2] - g.n[2] + i2 : i2;
    grid[(std::size_t(j0) * g.l[1] + j1) * g.l[2] + j2] = in[at];
}

__global__ void place(const C* x, const C* maps, Size g, int coils, C* grid) {
    const std::size_t all = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t n = std::size_t(g.n[0]) * g.n[1] * g.n[2], at = all % n;
    if (all >= n * coils) return;
    const int i2 = at % g.n[2], i1 = at / g.n[2] % g.n[1], i0 = at / g.n[2] / g.n[1];
    const C a = x[at], s = maps[all];
    grid += all / n * g.l[0] * g.l[1] * g.l[2];
    grid[(std::size_t(i0) * g.l[1] + i1) * g.l[2] + i2] = {a.x * s.x - a.y * s.y,
                                                           a.x * s.y + a.y * s.x};
}

__global__ void take(const C* grid, const C* maps, Size g, int coils, C* y) {
    const std::size_t at = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t n = std::size_t(g.n[0]) * g.n[1] * g.n[2];
    if (at >= n) return;
    const int i2 = at % g.n[2], i1 = at / g.n[2] % g.n[1], i0 = at / g.n[2] / g.n[1];
    grid += (std::size_t(i0) * g.l[1] + i1) * g.l[2] + i2;
    C sum = y[at];
    for (int c = 0; c < coils; ++c) {
        const C a = grid[c * (std::size_t(g.l[0]) * g.l[1] * g.l[2])], s = maps[c * n + at];
        sum.x += a.x * s.x + a.y * s.y;
        sum.y += a.y * s.x - a.x * s.y;
    }
    y[at] = sum;
}

__global__ void real_part(const C* in, float scale, std::size_t n, float* out) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = scale * in[i].x;
}

class PaddedCufft : public Method {
public:
    PaddedCufft(const Problem& p, const Settings& s)
        : g_(padded_shape(p.n)), coils_(p.coils), batch_(s.batch), grid_(voxels(g_.l) * s.batch) {
        if (coils_ % batch_) throw std::invalid_argument("the batch must divide the coils");
        const std::size_t n = voxels(g_.l);
        point_spread(p, s, g_, grid_.get());
        const int flat = g_.l[0] == 1;
        if (cufftPlanMany(&plan_, 3 - flat, g_.l.data() + flat, nullptr, 1, 0, nullptr, 1, 0,
                          CUFFT_C2C, batch_) != CUFFT_SUCCESS)
            throw std::runtime_error("cufftPlanMany");
        fft(CUFFT_FORWARD);
        kernel_ = Buffer<float>(n);
        real_part<<<blocks_for(n), 256>>>(grid_.get(), float(1.0 / double(n)), n, kernel_.get());
    }
    ~PaddedCufft() override { cufftDestroy(plan_); }
    void apply(const C* x, const C* maps, C* y) override {
        const std::size_t n = voxels(g_.n), l = voxels(g_.l);
        check(cudaMemsetAsync(y, 0, n * sizeof(C)), "memset");
        for (int c = 0; c < coils_; c += batch_) {
            to_grid(x, maps + c * n, g_, batch_, grid_.get());
            fft(CUFFT_FORWARD);
            times_real<<<blocks_for(l * batch_), 256>>>(grid_.get(), kernel_.get(), l, batch_);
            fft(CUFFT_INVERSE);
            from_grid(grid_.get(), maps + c * n, g_, batch_, y);
        }
    }

private:
    void fft(int direction) {
        if (cufftExecC2C(plan_, grid_.get(), grid_.get(), direction) != CUFFT_SUCCESS)
            throw std::runtime_error("cufftExecC2C");
    }
    Padded g_;
    int coils_, batch_;
    Buffer<C> grid_;
    Buffer<float> kernel_;
    cufftHandle plan_ = 0;
};

class Klens : public Method {
public:
    Klens(const Problem& p, const Settings& s) : coils_(p.coils), op_(make(p, s)) {}
    void apply(const C* x, const C* maps, C* y) override { op_.apply(x, maps, coils_, y); }

private:
    static klens::NormalOp make(const Problem& p, const Settings& s) {
        const Buffer<float> k0(p.k0), k1(p.k1), k2(p.k2), w(p.weights);
        return {p.n, {k0.get(), k1.get(), k2.get(), k0.size()}, w.get(), s.tolerance};
    }
    int coils_;
    klens::NormalOp op_;
};

}  // namespace

namespace {

// One coil at a time goes to the card: all the samples together do not fit on it.
template <class Type1>
void adjoint(const Problem& p, const C* maps, C* b, const Type1& type1) {
    const std::size_t n = voxels(p.n), m = p.k0.size();
    const Buffer<float> w(p.weights);
    Buffer<C> d(m), image(n);
    check(cudaMemsetAsync(b, 0, n * sizeof(C)), "memset");
    for (int c = 0; c < p.coils; ++c) {
        check(cudaMemcpy(d.get(), p.samples.data() + c * m, m * sizeof(C), cudaMemcpyHostToDevice),
              "samples");
        times_real<<<blocks_for(m), 256>>>(d.get(), w.get(), m, 1);
        type1(d.get(), image.get());
        add_conj_map<<<blocks_for(n), 256>>>(image.get(), maps + c * n, n, 1, b);
    }
    check(cudaDeviceSynchronize(), "right-hand side");
}

struct Cycles {
    Buffer<float> k0, k1, k2;
    explicit Cycles(const Problem& p) : k0(p.k0), k1(p.k1), k2(p.k2) {}
    operator klens::Trajectory() const { return {k0.get(), k1.get(), k2.get(), k0.size()}; }
};

struct Types : TypePair {
    Points points;
    Plan plan1, plan2;
    Types(const Problem& p, const Settings& s)
        : points(p), plan1(1, p.n, points, s, 1), plan2(2, p.n, points, s, 1) {}
    void type1(const C* d, C* f) override { plan1.run(const_cast<C*>(d), f); }
    void type2(const C* f, C* d) override { plan2.run(d, const_cast<C*>(f)); }
};

}  // namespace

std::unique_ptr<TypePair> make_cufinufft_types(const Problem& p, const Settings& s) {
    return std::make_unique<Types>(p, s);
}

void adjoint_klens(const Problem& p, const Settings& s, const C* maps, C* b) {
    klens::Nufft nufft(p.n, Cycles(p), s.tolerance);  // keeps its own copy of the points
    adjoint(p, maps, b, [&](const C* d, C* image) { nufft.type1(d, image); });
}

void adjoint_cufinufft(const Problem& p, const Settings& s, const C* maps, C* b) {
    const Points points(p);
    Plan plan(1, p.n, points, s, 1);
    adjoint(p, maps, b, [&](C* d, C* image) { plan.run(d, image); });
}

void simulate_samples(Problem& p) {
    const std::size_t n = voxels(p.n), m = p.k0.size();
    klens::Nufft nufft(p.n, Cycles(p), 1e-5, 2.0);
    const Buffer<C> x(p.x);
    Buffer<C> image(n), d(m);
    p.samples.resize(m * p.coils);
    for (int c = 0; c < p.coils; ++c) {
        const Buffer<C> map(std::vector<C>(p.maps.begin() + c * n, p.maps.begin() + (c + 1) * n));
        times_map<<<blocks_for(n), 256>>>(x.get(), map.get(), n, 1, image.get());
        nufft.type2(image.get(), d.get());
        check(cudaMemcpy(p.samples.data() + c * m, d.get(), m * sizeof(C), cudaMemcpyDeviceToHost),
              "samples");
    }
}

Padded padded_shape(Shape n) {
    Padded g{n, {}};
    for (int a = 0; a < 3; ++a)
        for (int m = n[a] == 1 ? 1 : 2 * n[a];; m += 2) {  // the usual choice: at least 2n, factors 2, 3, 5, 7
            int r = m;
            for (int q : {2, 3, 5, 7})
                while (r % q == 0) r /= q;
            if (r == 1) {
                g.l[a] = m;
                break;
            }
        }
    return g;
}

void point_spread(const Problem& p, const Settings& s, Padded g, C* grid) {
    check(cudaMemset(grid, 0, voxels(g.l) * sizeof(C)), "memset");
    const Points pts(p);
    const Buffer<float> w(p.weights);
    Plan plan(1, p.n, pts, s, 1);
    const std::size_t m = w.size();
    Buffer<C> strengths(m), octant(voxels(p.n));
    for (int o = 0; o < (p.n[0] == 1 ? 4 : 8); ++o) {
        const int o0 = o / 4, o1 = o / 2 % 2, o2 = o % 2;
        const auto shift = [&](int a, int side) { return float(p.n[a] / 2 - (side ? p.n[a] : 0)); };
        shifted_weights<<<blocks_for(m), 256>>>(pts.x.get(), pts.y.get(), pts.z.get(), w.get(), m,
                                                shift(0, o0), shift(1, o1), shift(2, o2),
                                                strengths.get());
        plan.run(strengths.get(), octant.get());
        place_octant<<<blocks_for(voxels(p.n)), 256>>>(octant.get(), Size(g), o0, o1, o2, grid);
        check(cudaDeviceSynchronize(), "point spread function");
    }
}

void to_grid(const C* x, const C* maps, Padded g, int coils, C* grid) {
    check(cudaMemsetAsync(grid, 0, voxels(g.l) * coils * sizeof(C)), "memset");
    place<<<blocks_for(voxels(g.n) * coils), 256>>>(x, maps, Size(g), coils, grid);
}

void from_grid(const C* grid, const C* maps, Padded g, int coils, C* y) {
    take<<<blocks_for(voxels(g.n)), 256>>>(grid, maps, Size(g), coils, y);
}

std::unique_ptr<Method> make_klens(const Problem& p, const Settings& s) {
    return std::make_unique<Klens>(p, s);
}
std::unique_ptr<Method> make_cufinufft_pair(const Problem& p, const Settings& s) {
    return std::make_unique<Pair>(p, s);
}
std::unique_ptr<Method> make_padded_cufft(const Problem& p, const Settings& s) {
    return std::make_unique<PaddedCufft>(p, s);
}
