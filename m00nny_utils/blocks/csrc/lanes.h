#ifndef LIBM00NNY_BLOCKS_LANES_H
#define LIBM00NNY_BLOCKS_LANES_H

#include <cstdint>

namespace m00nny::blocks {

constexpr int LANE_BYTES = 64;      // one register of AVX-512, two of AVX2, four of SSE or NEON

template <typename R>
struct Kernels
{
    // out = block * in, `block` row by row: [height][width][re, im]
    void (*bundle)(const R* block, const R* in, R* out, int height, int width);
    // out = block * (xr + i xi), `block` in strips of rows: [count][width][re, im][lanes]
    void (*strips)(const R* block, const R* xr, const R* xi, R* out, int count, int width);
    // adds conj(v) . w
    void (*dot)(const R* vr, const R* vi, const R* wr, const R* wi, std::int64_t n, double* re, double* im);
    // w += (a + ib) v
    void (*add)(const R* vr, const R* vi, R a, R b, R* wr, R* wi, std::int64_t n);
};

template <typename R> Kernels<R> plain();
#ifdef LIBM00NNY_X86
template <typename R> Kernels<R> avx2();
template <typename R> Kernels<R> avx512();
#endif

/* The best this processor can do. */
template <typename R>
const Kernels<R>& kernels()
{
    static const Kernels<R> best = []
    {
#ifdef LIBM00NNY_X86
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f")) return avx512<R>();
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return avx2<R>();
#endif
        return plain<R>();
    }();
    return best;
}

} // namespace m00nny::blocks
#endif // LIBM00NNY_BLOCKS_LANES_H
