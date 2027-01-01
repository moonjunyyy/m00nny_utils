#ifndef LIBM00NNY_ON_CARD_H
#define LIBM00NNY_ON_CARD_H

#include "device.h"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

namespace m00nny::device {

/* A card, and what lies on it by name: numbers, which are 64-bit ones here and there what the kernels are made with, and whole ones. */
struct OnCard
{
    struct Room { std::unique_ptr<Buffer> buffer; std::size_t bytes = 0; };

    const bool single;
    std::unique_ptr<Device> card;
    std::map<std::string, Room> rooms;
    std::vector<float> less;                    // on the way

    OnCard(const std::string& device, bool single) : single(single), card(open(device, single)) {}

    std::size_t each() const { return single ? sizeof(float) : sizeof(double); }
    Argument real(double x) const { return single ? Argument::of(static_cast<float>(x)) : Argument::of(x); }
    static Argument many(long x) { return Argument::of(static_cast<std::int64_t>(x)); }
    static Argument whole(int x) { return Argument::of(static_cast<std::int32_t>(x)); }
    Argument at(const std::string& name) const { return rooms.at(name).buffer->argument(); }

    Buffer& bytes(const std::string& name, std::size_t count)     // at least so large
    {
        Room& one = rooms[name];
        count = std::max<std::size_t>(count, 8);
        if (one.bytes < count) one.buffer.reset(), one.buffer = card->buffer(count), one.bytes = count;
        return *one.buffer;
    }
    Buffer& room(const std::string& name, long count) { return bytes(name, static_cast<std::size_t>(count) * each()); }

    void put(Buffer& to, const double* from, long count)
    {
        if (count < 1) return;
        if (!single) { card->write(to, 0, from, count * sizeof(double)); return; }
        less.assign(from, from + count);
        card->write(to, 0, less.data(), count * sizeof(float));
    }
    void put(const std::string& name, const double* from, long count) { put(room(name, count), from, count); }
    template <typename T>
    void lay(const std::string& name, const std::vector<T>& from) { Buffer& to = bytes(name, from.size() * sizeof(T)); if (!from.empty()) card->write(to, 0, from.data(), from.size() * sizeof(T)); }
    void take(const std::string& name, double* to, long count)
    {
        const Buffer& from = *rooms.at(name).buffer;
        if (!single) { card->read(from, 0, to, count * sizeof(double)); return; }
        less.resize(count);
        card->read(from, 0, less.data(), count * sizeof(float));
        std::copy(less.begin(), less.end(), to);
    }
    void take(const std::string& name, std::int32_t* to, long count) { card->read(*rooms.at(name).buffer, 0, to, count * sizeof(std::int32_t)); }

    void run(const char* kernel, long count, std::vector<Argument> arguments)       // the first argument is the count
    {
        arguments.insert(arguments.begin(), many(count));
        card->run(kernel, count, arguments);
    }
};

} // namespace m00nny::device
#endif // LIBM00NNY_ON_CARD_H
