#ifndef LIBM00NNY_CREW_H
#define LIBM00NNY_CREW_H

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

namespace m00nny::device {

/* Numbers that begin where the widest vector register wants them. */
constexpr int ALIGNED = 64;

template <typename R>
struct Aligned
{
    std::unique_ptr<R[], void (*)(void*)> data{nullptr, std::free};
    std::size_t size = 0;
    Aligned() = default;
    explicit Aligned(std::size_t count) : size(count)
    {
        const std::size_t bytes = (count * sizeof(R) + ALIGNED - 1) / ALIGNED * ALIGNED;
        void* place = std::aligned_alloc(ALIGNED, std::max<std::size_t>(bytes, ALIGNED));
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

} // namespace m00nny::device
#endif // LIBM00NNY_CREW_H
