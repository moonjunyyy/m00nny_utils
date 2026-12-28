#ifndef LIBM00NNY_BLOCKS_ENGINE_H
#define LIBM00NNY_BLOCKS_ENGINE_H

#include <complex>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace m00nny::blocks {

using Complex = std::complex<double>;

struct Entry { std::int32_t row, column, block; };

/*
A sparse matrix whose nonzeros are dense blocks of one size, taken from a bank: a block that stands in many places is
stored once. The element (i, j) of an entry's block stands at (row + i row_stride, column + j column_stride).
*/
struct BlockMatrix
{
    std::int64_t rows = 0, columns = 0;
    int height = 0, width = 0, row_stride = 1, column_stride = 1;
    const Complex* bank = nullptr;      // block by block, each row by row; not owned: it may be large
    std::int64_t bank_size = 0;         // numbers, not blocks
    std::vector<Entry> entries;

    void check() const;                 // throws std::invalid_argument for an entry that reaches outside
};

/*
Where the inner steps of GMRES are done, for x - F1 F2 .. x with block matrices F. The basis vectors and the vector at
work (w) stay on the device; only the small numbers come back.
*/
class Engine
{
public:
    virtual ~Engine() = default;
    virtual void start(const std::vector<Complex>& first, double scale) = 0;    // basis 0 = first * scale
    virtual void apply(int k) = 0;                                              // w = basis k - F1 F2 .. basis k
    virtual void project(int count, Complex* h) = 0;                            // h = basis^H w; w -= basis h
    virtual double norm() = 0;                                                  // of w
    virtual void keep(int k, double scale) = 0;                                 // basis k = w * scale
    virtual void combine(const std::vector<Complex>& y, std::vector<Complex>& x) = 0;   // x += basis y
};

struct Options
{
    std::string device = "cpu";         // cpu, opencl, cuda
    bool single = false;                // the inner steps in 32-bit numbers; what is left over is always taken in 64
    int threads = 1;                    // of the cpu
    int restart = 200, cycles = 20;
    double tolerance = 1e-8;
};

struct Outcome { std::vector<Complex> x; int steps = 0, cycles = 0; double left = 0.0; std::string device; };

std::vector<Complex> multiply(const BlockMatrix& matrix, const std::vector<Complex>& x, int threads);
Outcome solve(const std::vector<BlockMatrix>& factors, const std::vector<Complex>& b, const Options& options);

template <typename R>
std::unique_ptr<Engine> cpu_engine(const std::vector<BlockMatrix>& factors, int restart, int threads);
std::unique_ptr<Engine> device_engine(const std::string& device, const std::vector<BlockMatrix>& factors, int restart, bool single);

// "opencl: name", "cuda: name", for what would be used; empty when there is none, and then why
struct Found { std::string kind, name, why; };
std::vector<Found> devices();
// The kernels as PTX, by NVRTC alone: shows that they compile where there is no GPU.
std::string cuda_ptx(bool single);

} // namespace m00nny::blocks
#endif // LIBM00NNY_BLOCKS_ENGINE_H
