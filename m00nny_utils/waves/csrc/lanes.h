#ifndef LIBM00NNY_WAVES_LANES_H
#define LIBM00NNY_WAVES_LANES_H

#include "waves.h"

namespace m00nny::waves {

constexpr int GROUP = 64;               // places taken together: a few registers full, and all of it in the first cache

struct Kernels
{
    // adds the waves of all centres at up to GROUP places x, y to out: [waves][2][GROUP], real parts then imaginary
    void (*add)(const Sum& sum, const double* x, const double* y, int count, double* out);
    void (*extent)(const double* x, const double* y, int count, const double* centre, std::int64_t centres, double* least, double* most);
};

Kernels plain();
#ifdef LIBM00NNY_X86
Kernels avx2();
Kernels avx512();
#endif

} // namespace m00nny::waves
#endif // LIBM00NNY_WAVES_LANES_H
