#include "engine.h"
#include "lanes.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

/*
The processor's engine. There are two ways to use the lanes of a vector register, and a block goes the cheaper one:
- strips: the rows of the block lie in the lanes, for one vector. Nothing has to be gathered where the strides are 1.
- bundle: many vectors lie in the lanes, for one row. They are gathered and what comes out is scattered, which pays when
  that has to be done anyway and the block stands in many places.
The loops themselves are in lanes.cpp.
*/
namespace m00nny::blocks {

namespace {

constexpr int BYTES = LANE_BYTES;

template <typename R>
struct Aligned
{
    std::unique_ptr<R[], void (*)(void*)> data{nullptr, std::free};
    std::size_t size = 0;
    Aligned() = default;
    explicit Aligned(std::size_t count) : size(count)
    {
        const std::size_t bytes = (count * sizeof(R) + BYTES - 1) / BYTES * BYTES;
        void* place = std::aligned_alloc(BYTES, std::max<std::size_t>(bytes, BYTES));
        if (!place) throw std::bad_alloc();
        std::memset(place, 0, bytes);
        data.reset(static_cast<R*>(place));
    }
    R* get() const { return data.get(); }
};

/* Threads that wait for work; `run` gives every one, and the caller, the same function with its own number. */
class Crew
{
public:
    explicit Crew(int size) : size(std::max(size, 1))
    {
        for (int i = 1; i < this->size; i++) threads.emplace_back([this, i] { wait(i); });
    }
    ~Crew()
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            turn++;
        }
        begin.notify_all();
        for (std::thread& thread : threads) thread.join();
    }
    void run(const std::function<void(int)>& next)
    {
        if (size > 1)
        {
            {
                std::lock_guard<std::mutex> lock(mutex);
                work = &next;
                left = size - 1;
                turn++;
            }
            begin.notify_all();
        }
        next(0);
        if (size > 1)
        {
            std::unique_lock<std::mutex> lock(mutex);
            end.wait(lock, [this] { return left == 0; });
        }
    }
    const int size;

private:
    void wait(int number)
    {
        std::uint64_t seen = 0;
        while (true)
        {
            const std::function<void(int)>* now;
            {
                std::unique_lock<std::mutex> lock(mutex);
                begin.wait(lock, [&] { return turn != seen; });
                seen = turn;
                if (stopping) return;
                now = work;
            }
            (*now)(number);
            std::lock_guard<std::mutex> lock(mutex);
            if (--left == 0) end.notify_one();
        }
    }
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable begin, end;
    const std::function<void(int)>* work = nullptr;
    std::uint64_t turn = 0;
    int left = 0;
    bool stopping = false;
};

/* A block matrix ready to be multiplied: its entries in groups of one block each, each block laid out for its way. */
template <typename R>
class Factor
{
public:
    static constexpr int LANES = BYTES / static_cast<int>(sizeof(R));

    Factor(const BlockMatrix& from, int threads)
        : rows(from.rows), columns(from.columns), height(from.height), width(from.width),
          row_stride(from.row_stride), column_stride(from.column_stride), strip_count((height + LANES - 1) / LANES), entries(from.entries)
    {
        std::stable_sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.block < b.block; });
        const bool gathers = row_stride != 1 || column_stride != 1;
        const std::size_t strip_size = static_cast<std::size_t>(strip_count) * width * 2 * LANES, whole_size = static_cast<std::size_t>(height) * width * 2;
        std::size_t strip_space = 0, whole_space = 0;
        for (std::size_t i = 0; i < entries.size();)
        {
            std::size_t end = i;
            while (end < entries.size() && entries[end].block == entries[i].block) end++;
            std::size_t strip_at = 0, whole_at = 0;
            bool has_strips = false, has_whole = false;
            while (i < end)
            {
                const std::size_t some = std::min<std::size_t>(end - i, LANES);
                const bool bundled = gathers && 2 * some >= static_cast<std::size_t>(LANES);
                bool& has = bundled ? has_whole : has_strips;
                std::size_t &at = bundled ? whole_at : strip_at, &space = bundled ? whole_space : strip_space;
                if (!has) { at = space; space += bundled ? whole_size : strip_size; has = true; }
                groups.push_back({i, i + some, at, bundled});
                i += some;
            }
        }
        strip_bank = Aligned<R>(strip_space);
        whole_bank = Aligned<R>(whole_space);
        std::size_t strips_done = 0, whole_done = 0;
        for (const Group& group : groups)
        {
            if (group.at < (group.bundled ? whole_done : strips_done)) continue;        // laid out for the group before
            (group.bundled ? whole_done : strips_done) = group.at + 1;
            const Complex* block = from.bank + static_cast<std::int64_t>(entries[group.from].block) * height * width;
            R* to = (group.bundled ? whole_bank : strip_bank).get() + group.at;
            for (int i = 0; i < height; i++)
                for (int j = 0; j < width; j++)
                {
                    const Complex value = block[static_cast<std::ptrdiff_t>(i) * width + j];
                    const std::ptrdiff_t place = group.bundled ? 2 * (static_cast<std::ptrdiff_t>(i) * width + j)
                        : 2 * LANES * (static_cast<std::ptrdiff_t>(i / LANES) * width + j) + i % LANES;
                    to[place] = static_cast<R>(value.real());
                    to[place + (group.bundled ? 1 : LANES)] = static_cast<R>(value.imag());
                }
        }
        for (int t = 0; t < threads; t++)
        {
            scratch.emplace_back((static_cast<std::size_t>(strip_count) * LANES + width) * 2 * LANES);
            if (t) partial.emplace_back(static_cast<std::size_t>(rows) * 2);
        }
    }

    // y = F x, both in two parts: all the real, then all the imaginary
    void apply(const R* x, R* y, Crew& crew) const
    {
        const int size = std::min(crew.size, static_cast<int>(scratch.size()));
        const std::size_t some = std::max<std::size_t>(1, groups.size() / (static_cast<std::size_t>(size) * 16));
        std::atomic<std::size_t> next{0};
        crew.run([&](int thread)
        {
            if (thread >= size) return;
            R* to = thread ? partial[thread - 1].get() : y;
            std::memset(to, 0, sizeof(R) * 2 * static_cast<std::size_t>(rows));
            for (std::size_t at; (at = next.fetch_add(some)) < groups.size();)
                for (std::size_t g = at; g < std::min(at + some, groups.size()); g++)
                {
                    if (groups[g].bundled) together(groups[g], x, to, scratch[thread].get());
                    else for (std::size_t e = groups[g].from; e < groups[g].to; e++) alone(groups[g], entries[e], x, to, scratch[thread].get());
                }
        });
        for (int thread = 1; thread < size; thread++)
        {
            const R* from = partial[thread - 1].get();
            for (std::int64_t i = 0; i < 2 * rows; i++) y[i] += from[i];
        }
    }

    const std::int64_t rows, columns;

private:
    struct Group { std::size_t from, to, at; bool bundled; };

    void alone(const Group& group, const Entry& entry, const R* x, R* y, R* space) const
    {
        const R *re = x + entry.column, *im = re + columns;
        R* out = space;
        if (column_stride != 1)
        {
            R* near = space + static_cast<std::ptrdiff_t>(strip_count) * 2 * LANES;
            for (int j = 0; j < width; j++)
            {
                near[j] = re[static_cast<std::ptrdiff_t>(j) * column_stride];
                near[width + j] = im[static_cast<std::ptrdiff_t>(j) * column_stride];
            }
            re = near, im = near + width;
        }
        kernels<R>().strips(strip_bank.get() + group.at, re, im, out, strip_count, width);
        R *to_re = y + entry.row, *to_im = to_re + rows;
        for (int i = 0; i < height; i += LANES, out += 2 * LANES)
        {
            const int some = std::min(LANES, height - i);
            if (row_stride == 1 && some == LANES)
                for (int l = 0; l < LANES; l++) to_re[i + l] += out[l], to_im[i + l] += out[LANES + l];
            else
                for (int l = 0; l < some; l++)
                {
                    to_re[static_cast<std::ptrdiff_t>(i + l) * row_stride] += out[l];
                    to_im[static_cast<std::ptrdiff_t>(i + l) * row_stride] += out[LANES + l];
                }
        }
    }

    void together(const Group& group, const R* x, R* y, R* packed) const
    {
        const int lanes = static_cast<int>(group.to - group.from);
        const Entry* places = &entries[group.from];
        R* out = packed + static_cast<std::ptrdiff_t>(width) * 2 * LANES;
        if (lanes < LANES) std::memset(packed, 0, sizeof(R) * 2 * LANES * static_cast<std::size_t>(width));
        for (int j = 0; j < width; j++)
        {
            const R* from = x + static_cast<std::ptrdiff_t>(j) * column_stride;
            for (int l = 0; l < lanes; l++) packed[2 * LANES * j + l] = from[places[l].column];
            for (int l = 0; l < lanes; l++) packed[2 * LANES * j + LANES + l] = from[places[l].column + columns];
        }
        kernels<R>().bundle(whole_bank.get() + group.at, packed, out, height, width);
        for (int i = 0; i < height; i++)
        {
            R* to = y + static_cast<std::ptrdiff_t>(i) * row_stride;
            for (int l = 0; l < lanes; l++) to[places[l].row] += out[2 * LANES * i + l];
            for (int l = 0; l < lanes; l++) to[places[l].row + rows] += out[2 * LANES * i + LANES + l];
        }
    }

    const int height, width, row_stride, column_stride, strip_count;
    Aligned<R> strip_bank, whole_bank;
    std::vector<Entry> entries;
    std::vector<Group> groups;
    mutable std::vector<Aligned<R>> scratch, partial;
};

template <typename R>
class CpuEngine : public Engine
{
public:
    CpuEngine(const std::vector<BlockMatrix>& from, int restart, int threads) : crew(threads), n(from.front().rows)
    {
        for (const BlockMatrix& matrix : from) factors.emplace_back(matrix, crew.size);
        for (const auto& factor : factors) between.emplace_back(static_cast<std::size_t>(factor.rows) * 2);
        basis.reserve(static_cast<std::size_t>(restart) + 1);
        w = Aligned<R>(static_cast<std::size_t>(n) * 2);
    }

    void start(const std::vector<Complex>& first, double scale) override
    {
        R* v = vector(0);
        for (std::int64_t i = 0; i < n; i++)
        {
            v[i] = static_cast<R>(first[i].real() * scale);
            v[i + n] = static_cast<R>(first[i].imag() * scale);
        }
    }

    void apply(int k) override
    {
        const R* x = vector(k);
        for (std::size_t f = factors.size(); f-- > 0;)
        {
            factors[f].apply(x, between[f].get(), crew);
            x = between[f].get();
        }
        const R* v = vector(k);
        for (std::int64_t i = 0; i < 2 * n; i++) w.get()[i] = v[i] - x[i];
    }

    void project(int count, Complex* h) override
    {
        std::fill(h, h + count, Complex(0));
        parts([&](int, std::int64_t from, std::int64_t to, std::vector<double>& sums)
        {
            sums.assign(2 * static_cast<std::size_t>(count), 0.0);
            for (int k = 0; k < count; k++)
            {
                const R* v = basis[k].get();
                kernels<R>().dot(v + from, v + n + from, w.get() + from, w.get() + n + from, to - from, &sums[2 * k], &sums[2 * k + 1]);
            }
        });
        for (const auto& sums : gathered)
            for (int k = 0; k < count; k++) h[k] += Complex(sums[2 * k], sums[2 * k + 1]);
        parts([&](int, std::int64_t from, std::int64_t to, std::vector<double>&)
        {
            for (int k = 0; k < count; k++)
            {
                const R* v = basis[k].get();
                kernels<R>().add(v + from, v + n + from, static_cast<R>(-h[k].real()), static_cast<R>(-h[k].imag()), w.get() + from, w.get() + n + from, to - from);
            }
        });
    }

    double norm() override
    {
        double square = 0, none = 0;
        for (std::int64_t from = 0; from < n; from += PART)
            kernels<R>().dot(w.get() + from, w.get() + n + from, w.get() + from, w.get() + n + from, std::min(PART, n - from), &square, &none);
        return std::sqrt(square);
    }

    void keep(int k, double scale) override
    {
        R* v = vector(k);
        for (std::int64_t i = 0; i < 2 * n; i++) v[i] = static_cast<R>(w.get()[i] * scale);
    }

    void combine(const std::vector<Complex>& y, std::vector<Complex>& x) override
    {
        for (std::size_t k = 0; k < y.size(); k++)
        {
            const R* v = basis[k].get();
            for (std::int64_t i = 0; i < n; i++) x[i] += y[k] * Complex(v[i], v[i + n]);
        }
    }

private:
    static constexpr std::int64_t PART = 2048;      // of a vector: small enough that w stays near while the basis goes by

    template <typename F>
    void parts(F&& act)
    {
        const std::int64_t count = (n + PART - 1) / PART;
        gathered.assign(static_cast<std::size_t>(count), {});
        std::atomic<std::int64_t> next{0};
        const std::function<void(int)> work = [&](int thread)
        {
            for (std::int64_t at; (at = next.fetch_add(1)) < count;) act(thread, at * PART, std::min((at + 1) * PART, n), gathered[at]);
        };
        if (count > 4) crew.run(work); else work(0);
    }

    R* vector(int k)
    {
        while (static_cast<int>(basis.size()) <= k) basis.emplace_back(static_cast<std::size_t>(n) * 2);
        return basis[k].get();
    }

    Crew crew;
    const std::int64_t n;
    std::vector<Factor<R>> factors;
    std::vector<Aligned<R>> between, basis;
    Aligned<R> w;
    std::vector<std::vector<double>> gathered;
};

} // namespace

template <typename R>
std::unique_ptr<Engine> cpu_engine(const std::vector<BlockMatrix>& factors, int restart, int threads)
{
    return std::make_unique<CpuEngine<R>>(factors, restart, threads);
}
template std::unique_ptr<Engine> cpu_engine<double>(const std::vector<BlockMatrix>&, int, int);
template std::unique_ptr<Engine> cpu_engine<float>(const std::vector<BlockMatrix>&, int, int);

std::vector<Complex> multiply(const BlockMatrix& matrix, const std::vector<Complex>& x, int threads)
{
    Crew crew(threads);
    const Factor<double> factor(matrix, crew.size);
    Aligned<double> from(x.size() * 2), to(static_cast<std::size_t>(matrix.rows) * 2);
    for (std::size_t i = 0; i < x.size(); i++) from.get()[i] = x[i].real(), from.get()[i + x.size()] = x[i].imag();
    factor.apply(from.get(), to.get(), crew);
    std::vector<Complex> y(static_cast<std::size_t>(matrix.rows));
    for (std::size_t i = 0; i < y.size(); i++) y[i] = Complex(to.get()[i], to.get()[i + y.size()]);
    return y;
}

} // namespace m00nny::blocks
