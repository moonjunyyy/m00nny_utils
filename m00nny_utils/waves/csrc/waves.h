#ifndef LIBM00NNY_WAVES_H
#define LIBM00NNY_WAVES_H

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>

/*
    out[p][z] = sum over the centres c and the orders m of  a[c][p][m] h_m(k_p r) e^{i k_p (r - R_c)} e^{i m t}

r and t: the distance and the angle of the place z seen from the centre c. h_m(x) = H_m(x) e^{-i x}, the outgoing wave of
order m without its swing: h_0 and h_1 come from a table over r for each k, the others from their recurrence.

The table: a doubling of r is cut into four panels, so that the panel is the first bits of the number r itself; in each a
polynomial of degree 11 in t = -1 .. 1. The nearest singularity (r = 0) is nine half widths from a panel's middle, which
puts what is left out below the last bit.
*/
namespace m00nny::waves {

constexpr int TERMS = 12;               // of a polynomial, the highest power first; each: h_0 re, im, h_1 re, im

struct Sum
{
    std::int64_t places = 0, centres = 0;
    int waves = 0, most = 0, panels = 0;            // most: orders -most .. most
    const double* place = nullptr;                  // [places][x, y]
    const double* centre = nullptr;                 // [centres][x, y, R]
    const double* wave = nullptr;                   // [waves][k re, im, 1/k re, im]
    const double* table = nullptr;                  // [waves][panels][TERMS][4]
    const double* a = nullptr;                      // [centres][waves][2 most + 1][re, im]
    double first = 0;                               // where the first panel begins; what is nearer counts as this far
    double cutoff = 0;                              // a wave that has fallen by e^-cutoff since R is left out
};

/* Which panel r is in, counted from the panel that begins at `first`. */
inline std::int64_t key(double r) { return std::bit_cast<std::int64_t>(r) >> 50; }

// The nearest and the farthest pair, on the processor.
void extent(const double* place, std::int64_t places, const double* centre, std::int64_t centres, int threads, double* nearest, double* farthest);
void on_processor(const Sum& sum, int threads, double* out);                                // out: [waves][places][re, im]
void on_card(const Sum& sum, const std::string& device, bool single, double* out);

} // namespace m00nny::waves
#endif // LIBM00NNY_WAVES_H
