#pragma once
// Small DFTs and the in-place FFT stages that normal_op.cu uses.
#include <cuda_runtime.h>

namespace klens::fft {

using C = float2;
#define KLENS_FN __device__ __forceinline__

KLENS_FN C operator+(C a, C b) { return {a.x + b.x, a.y + b.y}; }
KLENS_FN C operator-(C a, C b) { return {a.x - b.x, a.y - b.y}; }
KLENS_FN C operator*(float s, C a) { return {s * a.x, s * a.y}; }
KLENS_FN C mul(C a, C b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
KLENS_FN C mul_conj(C a, C b) { return {a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y}; }  // a conj(b)
template <int S> KLENS_FN C times_j(C a) {  // a * (S j)
    if constexpr (S > 0) return {-a.y, a.x};
    else return {a.y, -a.x};
}
// a * w for the forward sign, a * conj(w) for the inverse sign. The tables hold exp(-j ...).
template <int S> KLENS_FN C turn(C a, C w) {
    if constexpr (S < 0) return mul(a, w);
    else return mul_conj(a, w);
}

// dft<R, S>: a[k] = sum over n of a[n] exp(S j 2 pi n k / R), in natural order.
template <int R, int S> struct Dft;

template <int S> struct Dft<2, S> {
    static KLENS_FN void run(C* a) {
        const C t = a[1];
        a[1] = a[0] - t;
        a[0] = a[0] + t;
    }
};
template <int S> struct Dft<3, S> {
    static KLENS_FN void run(C* a) {
        const C p = a[1] + a[2], q = times_j<S>(0.866025403784438647f * (a[1] - a[2]));
        const C m = a[0] - 0.5f * p;
        a[0] = a[0] + p;
        a[1] = m + q;
        a[2] = m - q;
    }
};
template <int S> struct Dft<4, S> {
    static KLENS_FN void run(C* a) {
        const C p = a[0] + a[2], q = a[0] - a[2], r = a[1] + a[3], s = times_j<S>(a[1] - a[3]);
        a[0] = p + r;
        a[1] = q + s;
        a[2] = p - r;
        a[3] = q - s;
    }
};
template <int S> struct Dft<5, S> {
    static KLENS_FN void run(C* a) {
        constexpr float c1 = 0.309016994374947424f, c2 = -0.809016994374947424f;
        constexpr float s1 = 0.951056516295153572f, s2 = 0.587785252292473129f;
        const C p1 = a[1] + a[4], m1 = a[1] - a[4], p2 = a[2] + a[3], m2 = a[2] - a[3];
        const C r1 = a[0] + c1 * p1 + c2 * p2, r2 = a[0] + c2 * p1 + c1 * p2;
        const C i1 = times_j<S>(s1 * m1 + s2 * m2), i2 = times_j<S>(s2 * m1 - s1 * m2);
        a[0] = a[0] + p1 + p2;
        a[1] = r1 + i1;
        a[2] = r2 + i2;
        a[3] = r2 - i2;
        a[4] = r1 - i1;
    }
};
template <int S> struct Dft<7, S> {
    static KLENS_FN void run(C* a) {
        constexpr float c1 = 0.623489801858733531f, c2 = -0.222520933956314404f,
                        c3 = -0.900968867902419126f;
        constexpr float s1 = 0.781831482468029809f, s2 = 0.974927912181823607f,
                        s3 = 0.433883739117558120f;
        const C p1 = a[1] + a[6], m1 = a[1] - a[6], p2 = a[2] + a[5], m2 = a[2] - a[5],
                p3 = a[3] + a[4], m3 = a[3] - a[4];
        const C r1 = a[0] + c1 * p1 + c2 * p2 + c3 * p3, r2 = a[0] + c2 * p1 + c3 * p2 + c1 * p3,
                r3 = a[0] + c3 * p1 + c1 * p2 + c2 * p3;
        const C i1 = times_j<S>(s1 * m1 + s2 * m2 + s3 * m3),
                i2 = times_j<S>(s2 * m1 - s3 * m2 - s1 * m3),
                i3 = times_j<S>(s3 * m1 - s1 * m2 + s2 * m3);
        a[0] = a[0] + p1 + p2 + p3;
        a[1] = r1 + i1;
        a[2] = r2 + i2;
        a[3] = r3 + i3;
        a[4] = r3 - i3;
        a[5] = r2 - i2;
        a[6] = r1 - i1;
    }
};
template <int S> struct Dft<6, S> {  // 3 x 2
    static KLENS_FN void run(C* a) {
        C e[3] = {a[0], a[2], a[4]}, o[3] = {a[1], a[3], a[5]};
        Dft<3, S>::run(e);
        Dft<3, S>::run(o);
        constexpr float h = 0.866025403784438647f;
        o[1] = turn<S>(o[1], {0.5f, -h});
        o[2] = turn<S>(o[2], {-0.5f, -h});
        for (int k = 0; k < 3; ++k) {
            a[k] = e[k] + o[k];
            a[k + 3] = e[k] - o[k];
        }
    }
};
template <int S> struct Dft<8, S> {  // 4 x 2
    static KLENS_FN void run(C* a) {
        C e[4] = {a[0], a[2], a[4], a[6]}, o[4] = {a[1], a[3], a[5], a[7]};
        Dft<4, S>::run(e);
        Dft<4, S>::run(o);
        constexpr float h = 0.707106781186547524f;
        o[1] = h * (o[1] + times_j<S>(o[1]));
        o[2] = times_j<S>(o[2]);
        o[3] = h * (times_j<S>(o[3]) - o[3]);
        for (int k = 0; k < 4; ++k) {
            a[k] = e[k] + o[k];
            a[k + 4] = e[k] - o[k];
        }
    }
};
template <int S> struct Dft<9, S> {  // 3 x 3
    static KLENS_FN void run(C* a) {
        C b[3][3];
        for (int i = 0; i < 3; ++i) {
            b[i][0] = a[i];
            b[i][1] = a[i + 3];
            b[i][2] = a[i + 6];
            Dft<3, S>::run(b[i]);
        }
        constexpr C w1{0.766044443118978035f, -0.642787609686539326f};
        constexpr C w2{0.173648177666930349f, -0.984807753012208059f};
        constexpr C w4{-0.939692620785908384f, -0.342020143325668734f};
        b[1][1] = turn<S>(b[1][1], w1);
        b[1][2] = turn<S>(b[1][2], w2);
        b[2][1] = turn<S>(b[2][1], w2);
        b[2][2] = turn<S>(b[2][2], w4);
        for (int k = 0; k < 3; ++k) {
            C c[3] = {b[0][k], b[1][k], b[2][k]};
            Dft<3, S>::run(c);
            for (int q = 0; q < 3; ++q) a[k + 3 * q] = c[q];
        }
    }
};

// w[k] = w1^k for k < R, from one table value. This is faster than one table load for each k, and
// it adds a rounding error of about one unit in the last place.
template <int R> KLENS_FN void powers(C w1, C* w) {
    w[0] = {1, 0};
    w[1] = w1;
    for (int k = 2; k < R; ++k) w[k] = mul(w[k / 2], w[k - k / 2]);
}

// exp(-j pi i / R) as a constant of the compiler, by the Taylor series.
template <int I, int R> struct HalfTurn {
    static constexpr double series(double x, double term, int k) {
        double sum = 0;
        for (; k < 40; k += 2) {
            sum += term;
            term *= -x * x / ((k + 1) * (k + 2));
        }
        return sum;
    }
    static constexpr double angle = 3.14159265358979323846 * I / R;
    static constexpr float re = float(series(angle, 1.0, 0));
    static constexpr float im = float(-series(angle, angle, 1));
};
template <int R, int I = 1> KLENS_FN void shift_half(const C* v, C* u) {  // u[i] = v[i] exp(-j pi i / R)
    if constexpr (I == 1) u[0] = v[0];
    if constexpr (I < R) {
        u[I] = mul(v[I], {HalfTurn<I, R>::re, HalfTurn<I, R>::im});
        shift_half<R, I + 1>(v, u);
    }
}

template <int R, int I = 0> KLENS_FN void add_shifted_half(const C* u, C* v) {  // v[i] += u[i] exp(+j pi i / R)
    if constexpr (I < R) {
        v[I] = v[I] + (I ? mul_conj(u[I], {HalfTurn<I, R>::re, HalfTurn<I, R>::im}) : u[I]);
        add_shifted_half<R, I + 1>(u, v);
    }
}

}  // namespace klens::fft
