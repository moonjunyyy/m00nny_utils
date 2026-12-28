#ifndef LIBM00NNY_BLOCKS_DEVICE_H
#define LIBM00NNY_BLOCKS_DEVICE_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace m00nny::blocks {

/* What a kernel is given: a buffer or a number, as the bytes the driver wants. */
struct Argument
{
    std::size_t size = 0;
    alignas(8) unsigned char bytes[8] = {};
    template <typename T>
    static Argument of(T value)
    {
        static_assert(sizeof(T) <= 8);
        Argument one;
        one.size = sizeof(T);
        std::memcpy(one.bytes, &value, sizeof(T));
        return one;
    }
};

/* Memory of the device; freed with the object. */
class Buffer
{
public:
    virtual ~Buffer() = default;
    virtual Argument argument() const = 0;
};

/*
A graphics card as the solver needs it. One engine uses one Device object, from one thread at a time; what is slow to
make (the context, the compiled kernels) is shared between them.
*/
class Device
{
public:
    virtual ~Device() = default;
    virtual std::unique_ptr<Buffer> buffer(std::size_t bytes) = 0;
    virtual void write(const Buffer& to, std::size_t offset, const void* from, std::size_t bytes) = 0;
    virtual void read(const Buffer& from, void* to, std::size_t bytes) = 0;         // after all that was run before
    virtual void run(const char* kernel, std::int64_t count, const std::vector<Argument>& arguments) = 0;
};

// Each throws std::runtime_error when there is no such device, saying why.
std::unique_ptr<Device> open_opencl(bool single);
std::unique_ptr<Device> open_cuda(bool single);
std::string opencl_name();
std::string cuda_name();

// The kernels, one text for both compilers; REAL is defined for it (float, double).
extern const char* const KERNELS;

/* A library found at run time. */
class Library
{
public:
    Library(const std::vector<std::string>& names, const char* what);   // throws when none of the names is there
    void* symbol(const char* name) const;                               // throws when it has no such function
    template <typename F> void find(F& function, const char* name) const { function = reinterpret_cast<F>(symbol(name)); }
private:
    void* handle = nullptr;
    std::string what;
};

} // namespace m00nny::blocks
#endif // LIBM00NNY_BLOCKS_DEVICE_H
