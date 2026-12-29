#include "lanes.h"

#include <cstddef>

/*
The loops that use the vector registers. This file is compiled once for each kind of processor (CMakeLists.txt gives
VARIANT its name and the compiler its flags), and lanes.h picks when the library runs. Nothing else may be included here
that makes a function: it would be compiled for a processor that may not be this one.
*/
namespace m00nny::blocks {
namespace {

#if defined(__AVX512F__)
constexpr int REGISTER = 64;
#elif defined(__AVX__)
constexpr int REGISTER = 32;
#else
constexpr int REGISTER = 16;        // SSE2, NEON
#endif
constexpr int PIECES = LANE_BYTES / REGISTER;

template <typename R> struct Register;
template <> struct Register<double> { typedef double type __attribute__((vector_size(REGISTER), may_alias)); };
template <> struct Register<float>  { typedef float  type __attribute__((vector_size(REGISTER), may_alias)); };

/*
All the lanes, as the registers this processor really has. (One vector type of 64 bytes would do, but where the registers
are smaller the compiler keeps it in memory.)
*/
template <typename R>
struct Lanes
{
    using V = typename Register<R>::type;
    V piece[PIECES];
    static Lanes zero() { Lanes z; for (V& p : z.piece) p = V{}; return z; }
    static const Lanes& at(const R* place) { return *reinterpret_cast<const Lanes*>(place); }
    void put(R* place) const { for (int p = 0; p < PIECES; p++) reinterpret_cast<V*>(place)[p] = piece[p]; }
    __attribute__((always_inline)) void add(const Lanes& a, R b) { for (int p = 0; p < PIECES; p++) piece[p] += a.piece[p] * b; }
    __attribute__((always_inline)) void take(const Lanes& a, R b) { for (int p = 0; p < PIECES; p++) piece[p] -= a.piece[p] * b; }
    friend Lanes operator+(Lanes a, const Lanes& b) { for (int p = 0; p < PIECES; p++) a.piece[p] += b.piece[p]; return a; }
    friend Lanes operator-(Lanes a, const Lanes& b) { for (int p = 0; p < PIECES; p++) a.piece[p] -= b.piece[p]; return a; }
};

// out = block * in for a bundle of vectors: in is [width][2] lanes and out [height][2], real then imaginary
template <typename R>
void bundle(const R* block, const R* in, R* out, int height, int width)
{
    constexpr int N = LANE_BYTES / static_cast<int>(sizeof(R));
    int i = 0;
    for (; i + 1 < height; i += 2)          // two rows at once: as many sums as the additions take time
    {
        const R *a = block + 2 * static_cast<std::ptrdiff_t>(i) * width, *b = a + 2 * width;
        Lanes<R> ar = Lanes<R>::zero(), ai = ar, br = ar, bi = ar;
        for (int j = 0; j < width; j++)
        {
            const Lanes<R> &xr = Lanes<R>::at(in + 2 * N * j), &xi = Lanes<R>::at(in + 2 * N * j + N);
            ar.add(xr, a[2 * j]), ai.add(xi, a[2 * j]), br.add(xr, b[2 * j]), bi.add(xi, b[2 * j]);
            ar.take(xi, a[2 * j + 1]), ai.add(xr, a[2 * j + 1]), br.take(xi, b[2 * j + 1]), bi.add(xr, b[2 * j + 1]);
        }
        ar.put(out + 2 * N * i), ai.put(out + 2 * N * i + N), br.put(out + 2 * N * (i + 1)), bi.put(out + 2 * N * (i + 1) + N);
    }
    for (; i < height; i++)
    {
        const R* a = block + 2 * static_cast<std::ptrdiff_t>(i) * width;
        Lanes<R> ar = Lanes<R>::zero(), ai = ar;
        for (int j = 0; j < width; j++)
        {
            const Lanes<R> &xr = Lanes<R>::at(in + 2 * N * j), &xi = Lanes<R>::at(in + 2 * N * j + N);
            ar.add(xr, a[2 * j]), ai.add(xi, a[2 * j]);
            ar.take(xi, a[2 * j + 1]), ai.add(xr, a[2 * j + 1]);
        }
        ar.put(out + 2 * N * i), ai.put(out + 2 * N * i + N);
    }
}

// out = block * (xr + i xi): the block in strips of rows, column by column, real lanes then imaginary
template <typename R>
void strips(const R* block, const R* xr, const R* xi, R* out, int count, int width)
{
    constexpr int N = LANE_BYTES / static_cast<int>(sizeof(R));
    for (int s = 0; s < count; s++, block += 2 * N * static_cast<std::ptrdiff_t>(width))
    {
        Lanes<R> rr = Lanes<R>::zero(), ii = rr, ri = rr, ir = rr;
        for (int j = 0; j < width; j++)
        {
            const Lanes<R> &re = Lanes<R>::at(block + 2 * N * j), &im = Lanes<R>::at(block + 2 * N * j + N);
            rr.add(re, xr[j]), ii.add(im, xi[j]), ri.add(re, xi[j]), ir.add(im, xr[j]);
        }
        (rr - ii).put(out + 2 * N * s);
        (ri + ir).put(out + 2 * N * s + N);
    }
}

// (re, im) of conj(v) . w
template <typename R>
void dot(const R* vr, const R* vi, const R* wr, const R* wi, std::int64_t n, double* re, double* im)
{
    R a = 0, b = 0;
    #pragma omp simd reduction(+ : a, b)
    for (std::int64_t i = 0; i < n; i++) { a += vr[i] * wr[i] + vi[i] * wi[i]; b += vr[i] * wi[i] - vi[i] * wr[i]; }
    *re += a, *im += b;
}
// w += (a + ib) v
template <typename R>
void add(const R* vr, const R* vi, R a, R b, R* wr, R* wi, std::int64_t n)
{
    #pragma omp simd
    for (std::int64_t i = 0; i < n; i++) { wr[i] += a * vr[i] - b * vi[i]; wi[i] += a * vi[i] + b * vr[i]; }
}

} // namespace

template <typename R> Kernels<R> VARIANT() { return {bundle<R>, strips<R>, dot<R>, add<R>}; }
template Kernels<double> VARIANT<double>();
template Kernels<float> VARIANT<float>();

} // namespace m00nny::blocks
