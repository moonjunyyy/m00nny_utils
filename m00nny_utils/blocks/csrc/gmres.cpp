#include "engine.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace m00nny::blocks {

void BlockMatrix::check() const
{
    if (height < 1 || width < 1 || row_stride < 1 || column_stride < 1) throw std::invalid_argument("a block has a height, a width and strides of 1 or more");
    const auto count = bank_size / (static_cast<std::int64_t>(height) * width);
    for (const Entry& e : entries)
        if (e.row < 0 || e.column < 0 || e.block < 0 || e.block >= count
            || e.row + static_cast<std::int64_t>(height - 1) * row_stride >= rows
            || e.column + static_cast<std::int64_t>(width - 1) * column_stride >= columns)
            throw std::invalid_argument("an entry reaches outside the matrix or names no block");
}

namespace {

double size_of(const std::vector<Complex>& v)
{
    double square = 0;
    for (const Complex& one : v) square += std::norm(one);
    return std::sqrt(square);
}

/*
One cycle: the correction to x that makes |r - A dx| smallest in the space of r, A r, A A r, .. The new vector is made
orthogonal twice where once loses digits. Returns the steps taken.
*/
int cycle(Engine& engine, const std::vector<Complex>& r, double size, double goal, int restart, std::vector<Complex>& x)
{
    std::vector<std::vector<Complex>> h;            // the columns of the triangle
    std::vector<Complex> g{Complex(size)}, sine, first(static_cast<std::size_t>(restart) + 1), second(first);
    std::vector<double> cosine;
    engine.start(r, 1.0 / size);
    int k = 0;
    for (; k < restart; k++)
    {
        engine.apply(k);
        engine.project(k + 1, first.data());
        double next = engine.norm();
        std::vector<Complex> column(first.begin(), first.begin() + k + 1);
        column.resize(static_cast<std::size_t>(k) + 2);
        double all = next * next;
        for (int i = 0; i <= k; i++) all += std::norm(column[i]);
        if (next * next < 0.5 * all)        // most of it was taken away, and digits with it
        {
            engine.project(k + 1, second.data());
            next = engine.norm();
            for (int i = 0; i <= k; i++) column[i] += second[i];
        }
        column[k + 1] = next;
        const bool done = !(next > 1e-14 * std::sqrt(all));     // the space holds the answer
        for (int i = 0; i < k; i++)
        {
            const Complex top = cosine[i] * column[i] + std::conj(sine[i]) * column[i + 1];
            column[i + 1] = -sine[i] * column[i] + cosine[i] * column[i + 1];
            column[i] = top;
        }
        // the rotation that takes the last one away
        const double a = std::abs(column[k]), whole = std::hypot(a, next);
        const double c = whole > 0 ? a / whole : 1.0;
        const Complex turn = a > 0 ? column[k] / a : Complex(1.0);
        const Complex s = whole > 0 ? next / whole * std::conj(turn) : Complex(0.0);
        cosine.push_back(c);
        sine.push_back(s);
        column[k] = turn * whole;
        column.pop_back();
        g.push_back(-s * g[k]);
        g[k] *= c;
        h.push_back(std::move(column));
        if (done || std::abs(g[k + 1]) <= goal) { k++; break; }
        if (k + 1 < restart) engine.keep(k + 1, 1.0 / next);
    }
    std::vector<Complex> y(static_cast<std::size_t>(k));
    for (int i = k - 1; i >= 0; i--)
    {
        Complex sum = g[i];
        for (int j = i + 1; j < k; j++) sum -= h[j][i] * y[j];
        y[i] = h[i][i] == Complex(0.0) ? Complex(0.0) : sum / h[i][i];
    }
    engine.combine(y, x);
    return k;
}

} // namespace

Outcome solve(const std::vector<BlockMatrix>& factors, const std::vector<Complex>& b, const Options& options)
{
    if (factors.empty()) throw std::invalid_argument("there is no factor");
    for (const BlockMatrix& factor : factors) factor.check();
    for (std::size_t i = 0; i + 1 < factors.size(); i++)
        if (factors[i].columns != factors[i + 1].rows) throw std::invalid_argument("the factors do not fit one another");
    const auto n = static_cast<std::int64_t>(b.size());
    if (factors.front().rows != n || factors.back().columns != n) throw std::invalid_argument("the factors and the right side differ in size");
    if (options.restart < 1 || options.cycles < 1) throw std::invalid_argument("restart and cycles are 1 or more");

    Outcome outcome;
    outcome.x.assign(b.size(), Complex(0.0));
    outcome.device = options.device;
    const double whole = size_of(b);
    if (whole == 0.0) return outcome;
    if (!std::isfinite(whole)) throw std::invalid_argument("the right side is not finite");

    const int restart = static_cast<int>(std::min<std::int64_t>(options.restart, n));
    // what is left over, always in 64 bits and on the processor, whatever does the steps
    const std::unique_ptr<Engine> exact = cpu_engine<double>(factors, 1, options.threads);
    std::unique_ptr<Engine> other;
    if (options.device != "cpu") other = device_engine(options.device, factors, restart, options.single);
    else if (options.single) other = cpu_engine<float>(factors, restart, options.threads);
    Engine& engine = other ? *other : *exact;

    std::vector<Complex> r = b;
    double size = whole;
    // 32-bit steps cannot go below their own rounding: they are asked for a part, and begun again from what is left
    const double part = options.single ? 1e-4 : 0.0;
    for (; outcome.cycles < options.cycles && size > options.tolerance * whole; outcome.cycles++)
    {
        const std::vector<Complex> before = outcome.x;
        outcome.steps += cycle(engine, r, size, std::max(0.5 * options.tolerance * whole, part * size), restart, outcome.x);
        exact->start(outcome.x, 1.0);
        exact->apply(0);
        std::vector<Complex> ax(b.size(), Complex(0.0));
        exact->keep(0, 1.0);
        exact->combine({Complex(1.0)}, ax);
        for (std::size_t i = 0; i < r.size(); i++) r[i] = b[i] - ax[i];
        const double now = size_of(r);
        if (!(now < size))          // no nearer: the numbers in use can do no more
        {
            outcome.x = before;
            break;
        }
        size = now;
    }
    outcome.left = size / whole;
    return outcome;
}

} // namespace m00nny::blocks
