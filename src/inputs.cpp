#include "phasor_sum.h"
#include <stdexcept>

namespace phasor_sum {

void check_inputs(const Samples& s, const Points& p) {
    const std::size_t M = s.kx.size(), N = p.x.size();
    if (s.ky.size() != M || s.kz.size() != M || s.mu_re.size() != M || s.mu_im.size() != M)
        throw std::invalid_argument("sample arrays differ in length");
    if (p.y.size() != N || p.z.size() != N)
        throw std::invalid_argument("point arrays differ in length");
}

}  // namespace phasor_sum
