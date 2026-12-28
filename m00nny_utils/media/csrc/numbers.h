#ifndef LIBM00NNY_MEDIA_NUMBERS_H
#define LIBM00NNY_MEDIA_NUMBERS_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace m00nny::media {

/* The shift and the scale of a channel, (x - mean) / std; none: the numbers as they are. One pair serves all channels. */
struct Scale
{
    std::vector<double> mean, std;
    bool none() const { return mean.empty(); }
    template <typename To, typename From>
    To operator()(From x, std::size_t channel) const
    {
        const std::size_t c = mean.size() == 1 ? 0 : channel;
        return static_cast<To>((static_cast<double>(x) - mean[c]) / std[c]);
    }
};

template <typename To, typename From>
void convert(const From* in, To* out, std::size_t count, std::size_t channels, const Scale& scale)
{
    if (scale.none())
    {
        if constexpr (std::is_same_v<To, From>) std::memcpy(out, in, count * sizeof(To));
        else for (std::size_t i = 0; i < count; i++) out[i] = static_cast<To>(in[i]);
    }
    else if constexpr (sizeof(From) == 1)                   // 256 values: each worked out once
    {
        std::vector<std::array<To, 256>> table(channels);
        for (std::size_t c = 0; c < channels; c++)
            for (std::size_t x = 0; x < 256; x++) table[c][x] = scale.operator()<To>(static_cast<From>(x), c);
        for (std::size_t i = 0; i + channels <= count; i += channels)
            for (std::size_t c = 0; c < channels; c++) out[i + c] = table[c][in[i + c]];
    }
    else
        for (std::size_t i = 0; i + channels <= count; i += channels)
            for (std::size_t c = 0; c < channels; c++) out[i + c] = scale.operator()<To>(in[i + c], c);
}

} // namespace m00nny::media
#endif // LIBM00NNY_MEDIA_NUMBERS_H
