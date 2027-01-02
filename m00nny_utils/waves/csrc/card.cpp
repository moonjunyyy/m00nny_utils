#include "device/device.h"
#include "waves.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

/* The same sum on a card: a thread for each place, through all centres and all waves. */
const char* const m00nny::device::KERNELS = KERNEL_WORDS R"(
#if WIDE
#define BITS long
#define FRACTION 52
#else
#define BITS int
#define FRACTION 23
#endif
#if defined(__CUDACC__)
#define BITS_OF(x) (*(BITS*)&(x))
#define REAL_OF(x) (*(REAL*)&(x))
#elif defined(__METAL_VERSION__)
#define BITS_OF(x) as_type<int>(x)
#define REAL_OF(x) as_type<float>(x)
#elif WIDE
#define BITS_OF(x) as_long(x)
#define REAL_OF(x) as_double(x)
#else
#define BITS_OF(x) as_int(x)
#define REAL_OF(x) as_float(x)
#endif
#define TERMS 12

// out [waves][places] of the places from .. from + count
KERNEL waves(long count, long from, long places, GLOBAL const REAL* place, GLOBAL const REAL* centre, GLOBAL const REAL* wave,
             GLOBAL const REAL* table, GLOBAL const REAL* a, GLOBAL REAL* out,
             int begin, int end, int waves, int most, int panels, REAL first, REAL cutoff)
{
    long i = AT;
    if (i >= count) return;
    REAL x = place[2 * (from + i)], y = place[2 * (from + i) + 1];
    REAL edge = first;
    BITS base = BITS_OF(edge) >> (FRACTION - 2);
    for (int c = begin; c < end; c++)
    {
        REAL dx = x - centre[3 * c], dy = y - centre[3 * c + 1], d = sqrt(dx * dx + dy * dy), r = d > first ? d : first;
        REAL ct = d > 0 ? dx / d : (REAL)1, st = d > 0 ? dy / d : (REAL)0, over_r = (REAL)1 / r, away = r - centre[3 * c + 2];
        BITS bits = BITS_OF(r);
        BITS low = (bits >> (FRACTION - 2)) << (FRACTION - 2), two = (bits >> FRACTION) << FRACTION;
        REAL begins = REAL_OF(low), eighth = (REAL)0.125 * REAL_OF(two), t = (r - begins) / eighth - (REAL)1;
        int panel = (int)((bits >> (FRACTION - 2)) - base);
        panel = panel < panels ? panel : panels - 1;
        for (int p = 0; p < waves; p++)
        {
            REAL kr = wave[4 * p], ki = wave[4 * p + 1], vr = wave[4 * p + 2] * over_r, vi = wave[4 * p + 3] * over_r;
            if (ki * away >= cutoff) continue;
            GLOBAL const REAL* f = table + ((long)p * panels + panel) * TERMS * 4;
            REAL lr = f[0], li = f[1], hr = f[2], hi = f[3];
            for (int j = 1; j < TERMS; j++)
            {
                lr = lr * t + f[4 * j]; li = li * t + f[4 * j + 1];
                hr = hr * t + f[4 * j + 2]; hi = hi * t + f[4 * j + 3];
            }
            GLOBAL const REAL* o = a + 2 * (((long)c * waves + p) * (2 * most + 1) + most);
            REAL sr = o[0] * lr - o[1] * li, si = o[0] * li + o[1] * lr, er = 1, ei = 0, sign = 1;
            for (int m = 1; m <= most; m++)
            {
                sign = -sign;
                REAL ur = o[2 * m], ui = o[2 * m + 1], dr = sign * o[-2 * m], di = sign * o[-2 * m + 1];
                REAL e = er * ct - ei * st;
                ei = er * st + ei * ct; er = e;
                REAL wr = (ur + dr) * er - (ui - di) * ei, wi = (ui + di) * er + (ur - dr) * ei;
                sr += hr * wr - hi * wi; si += hr * wi + hi * wr;
                REAL qr = 2 * m * vr, qi = 2 * m * vi, nr = qr * hr - qi * hi - lr, ni = qr * hi + qi * hr - li;
                lr = hr; li = hi; hr = nr; hi = ni;
            }
            REAL size = exp(-ki * away), cosine = cos(kr * away), sine = sin(kr * away);
            GLOBAL REAL* to = out + 2 * (p * places + from + i);
            to[0] += size * (sr * cosine - si * sine);
            to[1] += size * (sr * sine + si * cosine);
        }
    }
}
)";

namespace m00nny::waves {

namespace {

template <typename R>
void run(const Sum& sum, device::Device& card, double* out)
{
    using device::Argument;
    const auto send = [&](const double* from, std::int64_t count)
    {
        std::vector<R> all(from, from + count);
        auto buffer = card.buffer(std::max<std::size_t>(all.size(), 1) * sizeof(R));
        card.write(*buffer, 0, all.data(), all.size() * sizeof(R));
        return buffer;
    };
    const auto place = send(sum.place, 2 * sum.places), centre = send(sum.centre, 3 * sum.centres), wave = send(sum.wave, 4 * sum.waves),
               table = send(sum.table, static_cast<std::int64_t>(sum.waves) * sum.panels * TERMS * 4),
               a = send(sum.a, sum.centres * sum.waves * (2 * sum.most + 1) * 2);
    std::vector<R> all(2 * static_cast<std::size_t>(sum.waves) * static_cast<std::size_t>(sum.places), R(0));
    const auto to = card.buffer(all.size() * sizeof(R));
    card.write(*to, 0, all.data(), all.size() * sizeof(R));
    // in pieces: a card that also draws the screen is not held for seconds
    constexpr std::int64_t PLACES = 1 << 16, WORK = 1 << 26;
    for (std::int64_t from = 0; from < sum.places; from += PLACES)
    {
        const std::int64_t count = std::min(PLACES, sum.places - from), step = std::max<std::int64_t>(1, WORK / (count * sum.waves));
        for (std::int64_t begin = 0; begin < sum.centres; begin += step)
            card.run("waves", count, {Argument::of(count), Argument::of(from), Argument::of(sum.places), place->argument(), centre->argument(),
                wave->argument(), table->argument(), a->argument(), to->argument(), Argument::of(static_cast<int>(begin)),
                Argument::of(static_cast<int>(std::min(begin + step, sum.centres))), Argument::of(sum.waves), Argument::of(sum.most),
                Argument::of(sum.panels), Argument::of(static_cast<R>(sum.first)), Argument::of(static_cast<R>(sum.cutoff))});
    }
    card.read(*to, all.data(), all.size() * sizeof(R));
    std::copy(all.begin(), all.end(), out);
}

} // namespace

void on_card(const Sum& sum, const std::string& name, bool single, double* out)
{
    const auto card = device::open(name, single);
    if (single) run<float>(sum, *card, out);
    else run<double>(sum, *card, out);
}

} // namespace m00nny::waves
