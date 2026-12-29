#ifndef LIBM00NNY_DEVICE_H
#define LIBM00NNY_DEVICE_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace m00nny::device {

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
A graphics card as the extensions of this library use it (blocks, waves). One piece of work uses one Device object, from one
thread at a time; what is slow to make (the context, the compiled kernels) is shared between them.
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

/* OpenCL and CUDA there are here, each by the name of its device or why there is none. */
struct Found { std::string kind, name, why; };
std::vector<Found> devices();

std::unique_ptr<Device> open(const std::string& name, bool single);     // "opencl", "cuda"
std::string cuda_ptx(bool single);     // by NVRTC alone: shows that they compile where there is no card

/* The kernels of the extension, which gives this: KERNEL_WORDS and its own text, one for both compilers. */
extern const char* const KERNELS;

/* What the text may use beside REAL (float, double), WIDE (REAL has 64 bits), KERNEL, GLOBAL and AT, the number of the
   thread. A kernel's first argument is how many there are to be: threads past it (the last group is filled up) do nothing. */
#define KERNEL_WORDS R"(
#if defined(__CUDACC__)
#define KERNEL extern "C" __global__ void
#define GLOBAL
#define AT ((long)blockIdx.x * blockDim.x + threadIdx.x)
#else
#pragma OPENCL FP_CONTRACT ON
#if WIDE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
#define KERNEL __kernel void
#define GLOBAL __global
#define AT ((long)get_global_id(0))
#endif
)"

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

} // namespace m00nny::device
#endif // LIBM00NNY_DEVICE_H
