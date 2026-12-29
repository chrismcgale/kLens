#pragma once
#include "phasor_sum.h"
#include <algorithm>
#include <cmath>

namespace phasor_sum {

// Random k in [-kmax, kmax] cycles per unit length, random mu in [-1, 1].
Samples random_samples(std::size_t M, float kmax, unsigned seed);

// Cube of side^3 points spanning [-0.5, 0.5) on each axis.
Points cube_grid(int side);

struct Direction {  // unit vector, from the array towards the source
    double x, y, z;
};

// Direction with cosines (u, v) in front of an array that lies in the x-y plane.
inline Direction look(double u, double v) {
    return {u, v, std::sqrt(std::max(0.0, 1.0 - u * u - v * v))};
}

// One snapshot from a side x side array at half-wavelength spacing, for a distant
// source of amplitude 1. With time dependence exp(+j w t), an element nearer
// the source leads: s_m = exp(+j 2 pi p_m . u0 / lambda). The beamformer must remove
// that phase, so k_m = -p_m / lambda.
Samples array_snapshot(int side, Direction source);

// Look directions with z >= 0 on a steps x steps grid of u, v in [-1, 1]. steps >= 2.
Points look_grid(int steps);

}  // namespace phasor_sum
