#pragma once
#include "fhd.h"
#include <cmath>

// Random k in [-kmax, kmax] cycles per unit length, random mu in [-1, 1].
Samples random_samples(std::size_t M, float kmax, unsigned seed);

// Cube of side^3 points spanning [-0.5, 0.5) on each axis.
Points cube_grid(int side);

struct Direction { double x, y, z; };  // unit vector, array towards source

// Direction with cosines (u, v) in front of an array lying in the x-y plane.
inline Direction look(double u, double v) {
    return {u, v, std::sqrt(std::fmax(0.0, 1.0 - u * u - v * v))};
}

// One snapshot from a side x side array at half-wavelength spacing, for a distant
// source of amplitude 1. With time dependence exp(+j w t), an element nearer
// the source leads: s_m = exp(+j 2 pi p_m . u0 / lambda). The beamformer must undo
// that phase, so k_m = -p_m / lambda.
Samples array_snapshot(int side, Direction source);

// Look directions with z >= 0 on a steps x steps grid of u, v in [-1, 1].
Points look_grid(int steps);
