#include "solid.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace m00nny::simulator {

/*
Along each axis, how often a line to a place has crossed the surface: odd is inside. The three axes vote, so that a hole in
the surface, or a face doubled, spoils one line of one axis and not the body. The lines go a hair beside the middles of the
places, where no edge of a drawn body lies.
*/
void voxels(const double* triangles, long count, const int n[3], unsigned char* inside)
{
    const std::size_t all = static_cast<std::size_t>(n[0]) * n[1] * n[2];
    std::vector<unsigned char> votes(all, 0), flips(all);
    const std::size_t stride[3] = {static_cast<std::size_t>(n[1]) * n[2], static_cast<std::size_t>(n[2]), 1};
    for (int axis = 0; axis < 3; axis++)
    {
        const int u = (axis + 1) % 3, v = (axis + 2) % 3;
        std::fill(flips.begin(), flips.end(), 0);
        for (long t = 0; t < count; t++)
        {
            const double* const p = triangles + 9 * t;
            double a[3][3];                     // the corners, in places along u, v and the axis; the middle of place i is at i
            for (int c = 0; c < 3; c++)
            {
                a[c][0] = p[3 * c + u] * n[u] - 0.5 - 1.234567e-5, a[c][1] = p[3 * c + v] * n[v] - 0.5 - 2.345678e-5;
                a[c][2] = p[3 * c + axis] * n[axis] - 0.5;
            }
            const double area = (a[1][0] - a[0][0]) * (a[2][1] - a[0][1]) - (a[2][0] - a[0][0]) * (a[1][1] - a[0][1]);
            if (area == 0 || !std::isfinite(area)) continue;
            const auto between = [&](int c, int most, int& first, int& last)
            {
                first = static_cast<int>(std::ceil(std::clamp(std::min({a[0][c], a[1][c], a[2][c]}), -1.0, static_cast<double>(most))));
                last = static_cast<int>(std::floor(std::clamp(std::max({a[0][c], a[1][c], a[2][c]}), -1.0, static_cast<double>(most))));
                first = std::max(first, 0), last = std::min(last, most - 1);
            };
            int i0, i1, j0, j1;
            between(0, n[u], i0, i1), between(1, n[v], j0, j1);
            for (int i = i0; i <= i1; i++)
                for (int j = j0; j <= j1; j++)
                {
                    double weight[3], sum = 0;
                    bool in = true;
                    for (int c = 0; c < 3 && in; c++)
                    {
                        const double *const from = a[(c + 1) % 3], *const to = a[(c + 2) % 3];
                        weight[c] = ((to[0] - from[0]) * (j - from[1]) - (to[1] - from[1]) * (i - from[0])) / area;
                        in = weight[c] >= 0, sum += weight[c] * a[c][2];
                    }
                    if (!in) continue;
                    const int k = static_cast<int>(std::ceil(std::clamp(sum, -1.0, static_cast<double>(n[axis]))));
                    if (k < n[axis]) flips[i * stride[u] + j * stride[v] + std::max(k, 0) * stride[axis]] ^= 1;
                }
        }
        for (int i = 0; i < n[u]; i++)
            for (int j = 0; j < n[v]; j++)
            {
                unsigned char odd = 0;
                for (int k = 0; k < n[axis]; k++)
                {
                    const std::size_t here = i * stride[u] + j * stride[v] + k * stride[axis];
                    odd ^= flips[here];
                    votes[here] += odd;
                }
            }
    }
    for (std::size_t q = 0; q < all; q++) inside[q] = votes[q] >= 2;
}

void fill(const double* points, long count, const int* starts, long outlines, int width, int height, bool parity, unsigned char* inside)
{
    std::vector<int> turns(static_cast<std::size_t>(width + 1) * height, 0);
    for (long o = 0; o < outlines; o++)
    {
        const long first = std::clamp<long>(starts[o], 0, count), last = o + 1 < outlines ? std::clamp<long>(starts[o + 1], first, count) : count;
        for (long i = first; i < last; i++)
        {
            const double *a = points + 2 * i, *b = points + 2 * (i + 1 < last ? i + 1 : first);
            if (!std::isfinite(a[0] + a[1] + b[0] + b[1]) || a[1] == b[1]) continue;
            const int way = a[1] < b[1] ? 1 : -1;
            if (way < 0) std::swap(a, b);
            const int top = static_cast<int>(std::ceil(std::clamp(a[1] - 0.5, 0.0, static_cast<double>(height))));
            const int end = static_cast<int>(std::ceil(std::clamp(b[1] - 0.5, 0.0, static_cast<double>(height))));
            for (int y = top; y < end; y++)
            {
                const double x = a[0] + (y + 0.5 - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
                turns[static_cast<std::size_t>(y) * (width + 1) + static_cast<int>(std::ceil(std::clamp(x - 0.5, 0.0, static_cast<double>(width))))] += way;
            }
        }
    }
    for (int y = 0; y < height; y++)
        for (int x = 0, sum = 0; x < width; x++)
        {
            sum += turns[static_cast<std::size_t>(y) * (width + 1) + x];
            inside[static_cast<std::size_t>(y) * width + x] = parity ? sum & 1 : sum != 0;
        }
}

void shut(const unsigned char* marks, int width, int height, unsigned char* inside)
{
    std::memset(inside, 1, static_cast<std::size_t>(width) * height);
    std::vector<int> open;
    const auto reach = [&](int x, int y)
    {
        const std::size_t q = static_cast<std::size_t>(y) * width + x;
        if (marks[q] || !inside[q]) return;
        inside[q] = 0;
        open.push_back(x), open.push_back(y);
    };
    for (int x = 0; x < width; x++) reach(x, 0), reach(x, height - 1);
    for (int y = 0; y < height; y++) reach(0, y), reach(width - 1, y);
    while (!open.empty())
    {
        const int y = open.back(); open.pop_back();
        const int x = open.back(); open.pop_back();
        if (x > 0) reach(x - 1, y);
        if (x + 1 < width) reach(x + 1, y);
        if (y > 0) reach(x, y - 1);
        if (y + 1 < height) reach(x, y + 1);
    }
}

} // namespace m00nny::simulator
