#include "device.h"
#include "engine.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include <dlfcn.h>

namespace m00nny::blocks {

const char* const KERNELS = R"(
#if defined(__CUDACC__)
#define KERNEL extern "C" __global__ void
#define GLOBAL
#define AT ((long)blockIdx.x * blockDim.x + threadIdx.x)
#else
#pragma OPENCL FP_CONTRACT ON
#if WIDE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
#define KERNEL __kernel void
#define GLOBAL __global
#define AT ((long)get_global_id(0))
#endif
// count comes first everywhere: threads past it (the last group is filled up) have nothing to do.

KERNEL fill_zero(long count, GLOBAL REAL* y)
{
    long i = AT;
    if (i < count) { y[2 * i] = 0; y[2 * i + 1] = 0; }
}

// y = F x. A thread makes one number: row `line` of the blocks that stand in one block row, start[r] .. start[r + 1].
KERNEL multiply(long count, GLOBAL const REAL* bank, GLOBAL const int* rows, GLOBAL const int* start, GLOBAL const int* places,
                GLOBAL const REAL* x, long x_from, GLOBAL REAL* y, int height, int width, int row_stride, int column_stride)
{
    long i = AT;
    if (i >= count) return;
    int r = (int)(i / height), line = (int)(i % height);
    REAL re = 0, im = 0;
    for (int e = start[r]; e < start[r + 1]; e++)
    {
        GLOBAL const REAL* v = x + 2 * (x_from + places[2 * e]);
        GLOBAL const REAL* a = bank + 2 * (((long)places[2 * e + 1] * height + line) * width);
        for (int j = 0; j < width; j++)
        {
            REAL ar = a[2 * j], ai = a[2 * j + 1];
            REAL xr = v[2 * (long)j * column_stride], xi = v[2 * (long)j * column_stride + 1];
            re += ar * xr - ai * xi;
            im += ar * xi + ai * xr;
        }
    }
    long to = rows[r] + (long)line * row_stride;
    y[2 * to] = re;
    y[2 * to + 1] = im;
}

// w = basis k - y
KERNEL subtract(long count, GLOBAL const REAL* basis, long from, GLOBAL const REAL* y, GLOBAL REAL* w)
{
    long i = AT;
    if (i >= count) return;
    w[2 * i] = basis[2 * (from + i)] - y[2 * i];
    w[2 * i + 1] = basis[2 * (from + i) + 1] - y[2 * i + 1];
}

// conj(basis k) . w in `parts` pieces for each k: sums[k parts + p]
KERNEL dots(long count, GLOBAL const REAL* basis, long n, GLOBAL const REAL* w, int parts, GLOBAL REAL* sums)
{
    long t = AT;
    if (t >= count) return;
    GLOBAL const REAL* v = basis + 2 * (t / parts) * n;
    REAL re = 0, im = 0;
    for (long i = t % parts; i < n; i += parts)
    {
        REAL vr = v[2 * i], vi = v[2 * i + 1], wr = w[2 * i], wi = w[2 * i + 1];
        re += vr * wr + vi * wi;
        im += vr * wi - vi * wr;
    }
    sums[2 * t] = re;
    sums[2 * t + 1] = im;
}

// w -= basis h
KERNEL remove(long count, GLOBAL const REAL* basis, GLOBAL const REAL* h, int vectors, GLOBAL REAL* w)
{
    long i = AT;
    if (i >= count) return;
    REAL re = 0, im = 0;
    for (int k = 0; k < vectors; k++)
    {
        REAL vr = basis[2 * (k * count + i)], vi = basis[2 * (k * count + i) + 1], hr = h[2 * k], hi = h[2 * k + 1];
        re += vr * hr - vi * hi;
        im += vr * hi + vi * hr;
    }
    w[2 * i] -= re;
    w[2 * i + 1] -= im;
}

// basis k = w * scale
KERNEL keep(long count, GLOBAL const REAL* w, REAL scale, GLOBAL REAL* basis, long to)
{
    long i = AT;
    if (i >= count) return;
    basis[2 * (to + i)] = w[2 * i] * scale;
    basis[2 * (to + i) + 1] = w[2 * i + 1] * scale;
}
)";

// ── Library ──────────────────────────────────────────────────────────────

Library::Library(const std::vector<std::string>& names, const char* what) : what(what)
{
    for (const std::string& name : names)
        if ((handle = dlopen(name.c_str(), RTLD_LAZY | RTLD_LOCAL))) return;
    throw std::runtime_error("there is no " + this->what + " here (" + names.front() + ")");
}

void* Library::symbol(const char* name) const
{
    void* found = dlsym(handle, name);
    if (!found) throw std::runtime_error(what + " has no " + name);
    return found;
}

// ── the engine on a device ───────────────────────────────────────────────

namespace {

constexpr int PARTS = 512;          // pieces of a sum, added up by the processor

template <typename R>
class DeviceEngine : public Engine
{
public:
    DeviceEngine(std::unique_ptr<Device> on, const std::vector<BlockMatrix>& from, int restart)
        : device(std::move(on)), n(from.front().rows)
    {
        for (const BlockMatrix& matrix : from) factors.push_back(load(matrix));
        basis = make<R>(static_cast<std::size_t>(n) * 2 * (static_cast<std::size_t>(restart) + 1));
        w = make<R>(static_cast<std::size_t>(n) * 2);
        coefficients = make<R>(2 * (static_cast<std::size_t>(restart) + 1));
        sums = make<R>(2 * PARTS * (static_cast<std::size_t>(restart) + 1));
    }

    void start(const std::vector<Complex>& first, double scale) override
    {
        std::vector<R> all(2 * first.size());
        for (std::size_t i = 0; i < first.size(); i++)
        {
            all[2 * i] = static_cast<R>(first[i].real() * scale);
            all[2 * i + 1] = static_cast<R>(first[i].imag() * scale);
        }
        device->write(*basis, 0, all.data(), all.size() * sizeof(R));
    }

    void apply(int k) override
    {
        const Buffer* x = basis.get();
        std::int64_t from = k * n;
        for (std::size_t f = factors.size(); f-- > 0;)
        {
            const Factor& factor = factors[f];
            if (!factor.covered) device->run("fill_zero", factor.rows, {number(factor.rows), factor.out->argument()});
            device->run("multiply", factor.lines, {number(factor.lines), factor.bank->argument(), factor.row->argument(), factor.start->argument(),
                factor.places->argument(), x->argument(), number(from), factor.out->argument(),
                small(factor.height), small(factor.width), small(factor.row_stride), small(factor.column_stride)});
            x = factor.out.get();
            from = 0;
        }
        device->run("subtract", n, {number(n), basis->argument(), number(k * n), x->argument(), w->argument()});
    }

    void project(int count, Complex* h) override
    {
        add_up(*basis, count, h);
        std::vector<R> all(2 * static_cast<std::size_t>(count));
        for (int k = 0; k < count; k++) all[2 * k] = static_cast<R>(h[k].real()), all[2 * k + 1] = static_cast<R>(h[k].imag());
        device->write(*coefficients, 0, all.data(), all.size() * sizeof(R));
        device->run("remove", n, {number(n), basis->argument(), coefficients->argument(), small(count), w->argument()});
    }

    double norm() override
    {
        Complex square;
        add_up(*w, 1, &square);
        return std::sqrt(square.real());
    }

    void keep(int k, double scale) override
    {
        device->run("keep", n, {number(n), w->argument(), Argument::of(static_cast<R>(scale)), basis->argument(), number(k * n)});
    }

    void combine(const std::vector<Complex>& y, std::vector<Complex>& x) override
    {
        // w = 0 - basis (-y): no kernel of its own
        device->run("fill_zero", n, {number(n), w->argument()});
        std::vector<R> all(2 * y.size());
        for (std::size_t k = 0; k < y.size(); k++) all[2 * k] = static_cast<R>(-y[k].real()), all[2 * k + 1] = static_cast<R>(-y[k].imag());
        device->write(*coefficients, 0, all.data(), all.size() * sizeof(R));
        device->run("remove", n, {number(n), basis->argument(), coefficients->argument(), small(static_cast<int>(y.size())), w->argument()});
        std::vector<R> out(2 * x.size());
        device->read(*w, out.data(), out.size() * sizeof(R));
        for (std::size_t i = 0; i < x.size(); i++) x[i] += Complex(out[2 * i], out[2 * i + 1]);
    }

private:
    struct Factor
    {
        std::int64_t rows = 0, lines = 0;
        int height = 0, width = 0, row_stride = 1, column_stride = 1;
        bool covered = false;       // every row is made by some block
        std::unique_ptr<Buffer> bank, row, start, places, out;
    };

    static Argument number(std::int64_t value) { return Argument::of(value); }      // `long` of both compilers here
    static Argument small(int value) { return Argument::of(value); }

    template <typename T>
    std::unique_ptr<Buffer> make(std::size_t count) { return device->buffer(std::max<std::size_t>(count, 1) * sizeof(T)); }

    template <typename T>
    std::unique_ptr<Buffer> send(const std::vector<T>& values)
    {
        auto buffer = make<T>(values.size());
        if (!values.empty()) device->write(*buffer, 0, values.data(), values.size() * sizeof(T));
        return buffer;
    }

    Factor load(const BlockMatrix& matrix)
    {
        std::vector<std::size_t> order(matrix.entries.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return matrix.entries[a].row < matrix.entries[b].row; });
        std::vector<int> row, start, places;
        for (const std::size_t i : order)
        {
            const Entry& entry = matrix.entries[i];
            if (row.empty() || row.back() != entry.row)
            {
                row.push_back(entry.row);
                start.push_back(static_cast<int>(places.size() / 2));
            }
            places.push_back(entry.column);
            places.push_back(entry.block);
        }
        start.push_back(static_cast<int>(places.size() / 2));
        // a thread writes its number, it does not add: no two block rows may share one
        std::vector<char> made(static_cast<std::size_t>(matrix.rows), 0);
        for (const int first : row)
            for (int i = 0; i < matrix.height; i++)
                if (made[static_cast<std::size_t>(first + static_cast<std::int64_t>(i) * matrix.row_stride)]++)
                    throw std::invalid_argument("block rows that overlap in part are for the processor alone");
        std::vector<R> bank(2 * static_cast<std::size_t>(matrix.bank_size));
        for (std::int64_t i = 0; i < matrix.bank_size; i++)
            bank[2 * i] = static_cast<R>(matrix.bank[i].real()), bank[2 * i + 1] = static_cast<R>(matrix.bank[i].imag());

        Factor factor;
        factor.rows = matrix.rows;
        factor.lines = static_cast<std::int64_t>(row.size()) * matrix.height;
        factor.height = matrix.height, factor.width = matrix.width;
        factor.row_stride = matrix.row_stride, factor.column_stride = matrix.column_stride;
        factor.covered = std::find(made.begin(), made.end(), 0) == made.end();
        factor.bank = send(bank);
        factor.row = send(row);
        factor.start = send(start);
        factor.places = send(places);
        factor.out = make<R>(static_cast<std::size_t>(matrix.rows) * 2);
        return factor;
    }

    void add_up(const Buffer& vectors, int count, Complex* h)
    {
        const int parts = static_cast<int>(std::min<std::int64_t>(PARTS, n));
        const std::int64_t threads = static_cast<std::int64_t>(count) * parts;
        device->run("dots", threads, {number(threads), vectors.argument(), number(n), w->argument(), small(parts), sums->argument()});
        std::vector<R> all(2 * static_cast<std::size_t>(threads));
        device->read(*sums, all.data(), all.size() * sizeof(R));
        for (int k = 0; k < count; k++)
        {
            double re = 0, im = 0;
            for (int p = 0; p < parts; p++) re += all[2 * (static_cast<std::size_t>(k) * parts + p)], im += all[2 * (static_cast<std::size_t>(k) * parts + p) + 1];
            h[k] = Complex(re, im);
        }
    }

    std::unique_ptr<Device> device;         // first: the buffers go before it
    const std::int64_t n;
    std::vector<Factor> factors;
    std::unique_ptr<Buffer> basis, w, coefficients, sums;
};

} // namespace

std::unique_ptr<Engine> device_engine(const std::string& name, const std::vector<BlockMatrix>& factors, int restart, bool single)
{
    std::unique_ptr<Device> device;
    if (name == "opencl") device = open_opencl(single);
    else if (name == "cuda") device = open_cuda(single);
    else throw std::invalid_argument("no device is called " + name + ": cpu, opencl or cuda");
    if (single) return std::make_unique<DeviceEngine<float>>(std::move(device), factors, restart);
    return std::make_unique<DeviceEngine<double>>(std::move(device), factors, restart);
}

std::vector<Found> devices()
{
    std::vector<Found> all;
    const struct { const char* kind; std::string (*name)(); } kinds[] = {{"opencl", opencl_name}, {"cuda", cuda_name}};
    for (const auto& one : kinds)
    {
        Found found{one.kind, "", ""};
        try { found.name = one.name(); }
        catch (const std::exception& error) { found.why = error.what(); }
        all.push_back(found);
    }
    return all;
}

} // namespace m00nny::blocks
