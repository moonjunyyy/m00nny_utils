#ifndef LIBM00NNY_GUI_WORKER_H
#define LIBM00NNY_GUI_WORKER_H

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>

namespace m00nny::gui {

/*
A thread beside the window for which only the newest request counts: one that waits is dropped for a newer one, and one
that runs is told by `cancelled`. Long work asks it between its steps and returns early.
*/
class Worker
{
public:
    Worker() : thread([this] { loop(); }) {}
    ~Worker() { stop(); }
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    void submit(std::function<void()> work)
    {
        std::function<void()> dropped;      // destroyed after the lock is gone: it may own something with a lock of its own
        {
            std::lock_guard<std::mutex> lock(mutex);
            dropped = std::move(request);
            request = std::move(work);
            newest++;
        }
        wake.notify_one();
    }

    void stop()
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            newest++;
        }
        wake.notify_one();
        if (thread.joinable()) thread.join();
    }

    /* Which request a thread works on: a copy taken inside the work can be asked later, from any thread. */
    struct Ticket
    {
        const Worker* worker = nullptr;
        std::uint64_t number = 0;
        bool cancelled() const { return worker && worker->newest.load() != number; }
    };
    static Ticket& current()
    {
        static thread_local Ticket ticket;
        return ticket;
    }

private:
    void loop()
    {
        while (true)
        {
            std::function<void()> work;
            {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock, [this] { return stopping || request; });
                if (stopping) return;
                work = std::move(request);
                request = nullptr;
                current() = {this, newest.load()};
            }
            work();
        }
    }

    std::mutex mutex;
    std::condition_variable wake;
    std::function<void()> request;
    std::atomic<std::uint64_t> newest{0};
    bool stopping = false;
    std::thread thread;                     // last: it starts when the rest is there
};

} // namespace m00nny::gui
#endif // LIBM00NNY_GUI_WORKER_H
