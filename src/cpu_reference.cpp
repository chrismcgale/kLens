#include "fhd.h"
#include <cmath>

Result fhd_reference(const Samples& s, const Points& p) {
    const double two_pi = 2.0 * std::acos(-1.0);
    Result out{std::vector<float>(p.size()), std::vector<float>(p.size())};
    for (std::size_t n = 0; n < p.size(); ++n) {
        double r = 0, i = 0;
        for (std::size_t m = 0; m < s.size(); ++m) {
            const double phase = two_pi * (double(s.kx[m]) * p.x[n] +
                                           double(s.ky[m]) * p.y[n] +
                                           double(s.kz[m]) * p.z[n]);
            const double c = std::cos(phase), q = std::sin(phase);
            r += s.rMu[m] * c - s.iMu[m] * q;
            i += s.iMu[m] * c + s.rMu[m] * q;
        }
        out.r[n] = float(r);
        out.i[n] = float(i);
    }
    return out;
}
