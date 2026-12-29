#include "phasor_sum.h"
#include <cmath>
#include <numbers>

namespace phasor_sum {

Result sum_reference(const Samples& s, const Points& p) {
    check_inputs(s, p);
    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    Result out{std::vector<float>(p.size()), std::vector<float>(p.size())};
    for (std::size_t n = 0; n < p.size(); ++n) {
        double re = 0, im = 0;
        for (std::size_t m = 0; m < s.size(); ++m) {
            const double phase = kTwoPi * (double(s.kx[m]) * p.x[n] + double(s.ky[m]) * p.y[n] +
                                           double(s.kz[m]) * p.z[n]);
            const double c = std::cos(phase), q = std::sin(phase);
            re += s.mu_re[m] * c - s.mu_im[m] * q;
            im += s.mu_im[m] * c + s.mu_re[m] * q;
        }
        out.re[n] = float(re);
        out.im[n] = float(im);
    }
    return out;
}

}  // namespace phasor_sum
