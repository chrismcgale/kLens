#include "scenes.h"
#include <numbers>
#include <random>
#include <stdexcept>

namespace phasor_sum {

Samples random_samples(std::size_t M, float kmax, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> k(-kmax, kmax), a(-1.f, 1.f);
    Samples s;
    for (std::size_t m = 0; m < M; ++m) {
        s.kx.push_back(k(gen));
        s.ky.push_back(k(gen));
        s.kz.push_back(k(gen));
        s.mu_re.push_back(a(gen));
        s.mu_im.push_back(a(gen));
    }
    return s;
}

Points cube_grid(int side) {
    Points p;
    for (int i = 0; i < side; ++i)
        for (int j = 0; j < side; ++j)
            for (int l = 0; l < side; ++l) {
                p.x.push_back(float(i) / side - 0.5f);
                p.y.push_back(float(j) / side - 0.5f);
                p.z.push_back(float(l) / side - 0.5f);
            }
    return p;
}

Samples array_snapshot(int side, Direction u0) {
    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    Samples s;
    for (int i = 0; i < side; ++i)
        for (int j = 0; j < side; ++j) {
            const double px = 0.5 * (i - 0.5 * (side - 1));  // in wavelengths
            const double py = 0.5 * (j - 0.5 * (side - 1));
            const double phase = kTwoPi * (px * u0.x + py * u0.y);
            s.kx.push_back(float(-px));
            s.ky.push_back(float(-py));
            s.kz.push_back(0.f);
            s.mu_re.push_back(float(std::cos(phase)));
            s.mu_im.push_back(float(std::sin(phase)));
        }
    return s;
}

Points look_grid(int steps) {
    if (steps < 2) throw std::invalid_argument("look_grid needs at least 2 steps");
    Points p;
    for (int i = 0; i < steps; ++i)
        for (int j = 0; j < steps; ++j) {
            const double u = -1.0 + 2.0 * i / (steps - 1);
            const double v = -1.0 + 2.0 * j / (steps - 1);
            if (u * u + v * v > 1.0) continue;
            const Direction d = look(u, v);
            p.x.push_back(float(d.x));
            p.y.push_back(float(d.y));
            p.z.push_back(float(d.z));
        }
    return p;
}

}  // namespace phasor_sum
