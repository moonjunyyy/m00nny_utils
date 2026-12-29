#include "lanes.h"

#include <algorithm>
#include <cmath>
#include <cstring>

/*
The loops that use the vector registers, compiled once for each kind of processor (device/extension.cmake). Every loop over
a group of places is written so that the compiler can lay it into lanes: no branch, no call.
*/
namespace m00nny::waves {
namespace {

using Bits = std::int64_t;

constexpr double ROUND = 6755399441055744.0;    // 1.5 * 2^52: added, it leaves the nearest whole number in the last bits

/* e^x, x not above 700. */
__attribute__((always_inline)) inline double power(double x)
{
    x = x < -700 ? -700 : x;
    const double shifted = x * 1.4426950408889634 + ROUND, n = shifted - ROUND;
    const double r = (x - n * 6.93147180369123816490e-01) - n * 1.90821492927058770002e-10;
    double p = 1.6059043836821613e-10;                                              // 1 / 13!
    p = p * r + 2.08767569878681e-09;      p = p * r + 2.505210838544172e-08;     p = p * r + 2.755731922398589e-07;
    p = p * r + 2.7557319223985893e-06;    p = p * r + 2.48015873015873e-05;      p = p * r + 1.984126984126984e-04;
    p = p * r + 1.3888888888888889e-03;    p = p * r + 8.333333333333333e-03;     p = p * r + 4.1666666666666664e-02;
    p = p * r + 1.6666666666666666e-01;    p = p * r + 0.5;                       p = p * r + 1.0;
    p = p * r + 1.0;
    return p * std::bit_cast<double>((std::bit_cast<Bits>(shifted) + 1023) << 52);
}

/* cos x and sin x, |x| below about a million. */
__attribute__((always_inline)) inline void turn(double x, double& cosine, double& sine)
{
    const double shifted = x * 6.36619772367581382433e-01 + ROUND, n = shifted - ROUND;
    const double r = (x - n * 1.57079632673412561417e+00) - n * 6.07710050650619224932e-11, q = r * r;
    double s = -7.647163731819816e-13;                                              // - 1 / 15!
    s = s * q + 1.6059043836821613e-10;    s = s * q - 2.505210838544172e-08;     s = s * q + 2.7557319223985893e-06;
    s = s * q - 1.984126984126984e-04;     s = s * q + 8.333333333333333e-03;     s = s * q - 1.6666666666666666e-01;
    s = r + r * q * s;
    double c = 4.779477332387385e-14;                                               // 1 / 16!
    c = c * q - 1.1470745597729725e-11;    c = c * q + 2.08767569878681e-09;      c = c * q - 2.755731922398589e-07;
    c = c * q + 2.48015873015873e-05;      c = c * q - 1.3888888888888889e-03;    c = c * q + 4.1666666666666664e-02;
    c = 1.0 - (0.5 * q - q * q * c);
    // a quarter turn swaps the two, half a turn takes their signs
    const Bits quarter = std::bit_cast<Bits>(shifted), swap = -(quarter & 1);
    const Bits sb = std::bit_cast<Bits>(s), cb = std::bit_cast<Bits>(c);
    sine = std::bit_cast<double>(((sb & ~swap) | (cb & swap)) ^ ((quarter & 2) << 62));
    cosine = std::bit_cast<double>(((cb & ~swap) | (sb & swap)) ^ (((quarter + 1) & 2) << 62));
}

typedef double Four __attribute__((vector_size(32), may_alias, aligned(8)));

struct alignas(64) Lane { double v[GROUP]; double& operator[](int j) { return v[j]; } double operator[](int j) const { return v[j]; } };

void add(const Sum& sum, const double* x, const double* y, int count, double* out)
{
    const Bits base = key(sum.first), last = sum.panels - 1;
    Lane r, over_r, ct, st, at, away, h0r, h0i, h1r, h1i, lr, li, hr, hi, er, ei, sr, si;
    Bits panel[GROUP];
    for (std::int64_t c = 0; c < sum.centres; c++)
    {
        const double cx = sum.centre[3 * c], cy = sum.centre[3 * c + 1], from = sum.centre[3 * c + 2];
        double nearest = INFINITY;
#pragma omp simd reduction(min : nearest)
        for (int j = 0; j < count; j++)
        {
            const double dx = x[j] - cx, dy = y[j] - cy, d = std::sqrt(dx * dx + dy * dy), far = d > sum.first ? d : sum.first;
            r[j] = far, over_r[j] = 1.0 / far;
            // at the centre itself (closer than `first`) the angle is that of the x axis
            ct[j] = d > 0 ? dx / (d > 0 ? d : 1.0) : 1.0, st[j] = d > 0 ? dy / (d > 0 ? d : 1.0) : 0.0;
            const Bits bits = std::bit_cast<Bits>(far);
            const double begins = std::bit_cast<double>(bits & ~((Bits{1} << 50) - 1)), eighth = 0.125 * std::bit_cast<double>(bits & ~((Bits{1} << 52) - 1));
            at[j] = (far - begins) / eighth - 1.0;
            const Bits p = (bits >> 50) - base;
            panel[j] = p < last ? p : last;
            away[j] = far - from;
            nearest = away[j] < nearest ? away[j] : nearest;
        }
        for (int p = 0; p < sum.waves; p++)
        {
            const double kr = sum.wave[4 * p], ki = sum.wave[4 * p + 1], vr = sum.wave[4 * p + 2], vi = sum.wave[4 * p + 3];
            if (ki * nearest >= sum.cutoff) continue;
            const double* const table = sum.table + static_cast<std::ptrdiff_t>(p) * sum.panels * TERMS * 4;
            for (int j = 0; j < count; j++)                 // the four polynomials of a place, side by side
            {
                const Four* term = reinterpret_cast<const Four*>(table + panel[j] * TERMS * 4);
                const double t = at[j];
                Four f = term[0];
                for (int i = 1; i < TERMS; i++) f = f * t + term[i];
                h0r[j] = f[0], h0i[j] = f[1], h1r[j] = f[2], h1i[j] = f[3];
            }
            const double* const a = sum.a + 2 * (c * sum.waves + p) * (2 * sum.most + 1) + 2 * sum.most;    // of order 0
#pragma omp simd
            for (int j = 0; j < count; j++)
            {
                sr[j] = a[0] * h0r[j] - a[1] * h0i[j], si[j] = a[0] * h0i[j] + a[1] * h0r[j];
                lr[j] = h0r[j], li[j] = h0i[j], hr[j] = h1r[j], hi[j] = h1i[j];
                er[j] = 1.0, ei[j] = 0.0;
            }
            for (int m = 1; m <= sum.most; m++)
            {
                // h_-m = (-1)^m h_m
                const double sign = m % 2 ? -1.0 : 1.0, ur = a[2 * m], ui = a[2 * m + 1], dr = sign * a[-2 * m], di = sign * a[-2 * m + 1];
                const double gr = 2 * m * vr, gi = 2 * m * vi;
#pragma omp simd
                for (int j = 0; j < count; j++)
                {
                    const double e = er[j] * ct[j] - ei[j] * st[j], f = er[j] * st[j] + ei[j] * ct[j];
                    er[j] = e, ei[j] = f;
                    const double wr = (ur + dr) * e - (ui - di) * f, wi = (ui + di) * e + (ur - dr) * f;
                    sr[j] += hr[j] * wr - hi[j] * wi, si[j] += hr[j] * wi + hi[j] * wr;
                    const double qr = gr * over_r[j], qi = gi * over_r[j];          // 2 m / x
                    const double nr = qr * hr[j] - qi * hi[j] - lr[j], ni = qr * hi[j] + qi * hr[j] - li[j];
                    lr[j] = hr[j], li[j] = hi[j], hr[j] = nr, hi[j] = ni;
                }
            }
            double* const to_r = out + static_cast<std::ptrdiff_t>(p) * 2 * GROUP;
            double* const to_i = to_r + GROUP;
#pragma omp simd
            for (int j = 0; j < count; j++)
            {
                double cosine, sine;
                turn(kr * away[j], cosine, sine);
                const double size = ki * away[j] < sum.cutoff ? power(-ki * away[j]) : 0.0;
                to_r[j] += size * (sr[j] * cosine - si[j] * sine);
                to_i[j] += size * (sr[j] * sine + si[j] * cosine);
            }
        }
    }
}

void extent(const double* x, const double* y, int count, const double* centre, std::int64_t centres, double* least, double* most)
{
    double low = *least, high = *most;
    for (std::int64_t c = 0; c < centres; c++)
    {
        const double cx = centre[3 * c], cy = centre[3 * c + 1];
#pragma omp simd reduction(min : low) reduction(max : high)
        for (int j = 0; j < count; j++)
        {
            const double dx = x[j] - cx, dy = y[j] - cy, d = dx * dx + dy * dy;
            low = d < low ? d : low;
            high = d > high ? d : high;
        }
    }
    *least = low, *most = high;
}

} // namespace

Kernels VARIANT() { return {add, extent}; }

} // namespace m00nny::waves
