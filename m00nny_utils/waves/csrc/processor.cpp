#include "device/crew.h"
#include "lanes.h"

#include <atomic>
#include <cmath>
#include <limits>

namespace m00nny::waves {

namespace {

const Kernels& kernels()                // the best this processor can do
{
    static const Kernels best = []
    {
#ifdef LIBM00NNY_X86
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f")) return avx512();
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return avx2();
#endif
        return plain();
    }();
    return best;
}

/* work(number of the thread, x, y, count, place of the first) for groups of places, whichever thread is free. */
template <typename F>
void in_groups(const double* place, std::int64_t places, int threads, F&& work)
{
    const std::int64_t groups = (places + GROUP - 1) / GROUP;
    device::Crew crew(static_cast<int>(std::min<std::int64_t>(std::max(threads, 1), std::max<std::int64_t>(groups, 1))));
    std::atomic<std::int64_t> next{0};
    crew.run([&](int number)
    {
        double x[GROUP], y[GROUP];
        for (std::int64_t g; (g = next.fetch_add(1)) < groups;)
        {
            const std::int64_t first = g * GROUP;
            const int count = static_cast<int>(std::min<std::int64_t>(GROUP, places - first));
            for (int j = 0; j < count; j++) x[j] = place[2 * (first + j)], y[j] = place[2 * (first + j) + 1];
            work(number, x, y, count, first);
        }
    });
}

} // namespace

void extent(const double* place, std::int64_t places, const double* centre, std::int64_t centres, int threads, double* nearest, double* farthest)
{
    std::vector<double> least(static_cast<std::size_t>(std::max(threads, 1)), std::numeric_limits<double>::infinity()), most(least.size(), 0.0);
    in_groups(place, places, threads, [&](int number, const double* x, const double* y, int count, std::int64_t)
    { kernels().extent(x, y, count, centre, centres, &least[static_cast<std::size_t>(number)], &most[static_cast<std::size_t>(number)]); });
    *nearest = std::sqrt(*std::min_element(least.begin(), least.end()));
    *farthest = std::sqrt(*std::max_element(most.begin(), most.end()));
}

void on_processor(const Sum& sum, int threads, double* out)
{
    const std::size_t size = static_cast<std::size_t>(sum.waves) * 2 * GROUP;
    std::vector<device::Aligned<double>> own;
    for (int i = 0; i < std::max(threads, 1); i++) own.emplace_back(size);
    in_groups(sum.place, sum.places, threads, [&](int number, const double* x, const double* y, int count, std::int64_t first)
    {
        double* const here = own[static_cast<std::size_t>(number)].get();
        std::fill(here, here + size, 0.0);
        kernels().add(sum, x, y, count, here);
        for (int p = 0; p < sum.waves; p++)
            for (int j = 0; j < count; j++)
            {
                double* const to = out + 2 * (static_cast<std::int64_t>(p) * sum.places + first + j);
                to[0] = here[(2 * p) * GROUP + j], to[1] = here[(2 * p + 1) * GROUP + j];
            }
    });
}

} // namespace m00nny::waves
