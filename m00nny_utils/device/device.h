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
    bool memory = false;                        // a buffer, where the driver is told so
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
    virtual void read(const Buffer& from, std::size_t offset, void* to, std::size_t bytes) = 0;     // after all that was run before
    void read(const Buffer& from, void* to, std::size_t bytes) { read(from, 0, to, bytes); }
    virtual void run(const char* kernel, std::int64_t count, const std::vector<Argument>& arguments) = 0;
};

// Each throws std::runtime_error when there is no such device, saying why.
std::unique_ptr<Device> open_opencl(bool single);
std::unique_ptr<Device> open_cuda(bool single);
std::unique_ptr<Device> open_metal(bool single);

/* OpenCL, CUDA and Metal there are here, each by the name of its device or why there is none. */
struct Found { std::string kind, name, why; bool card = false, doubles = false; };      // card: a graphics card, and not a processor by OpenCL's way; doubles: has 64-bit numbers
Found opencl_found();
Found cuda_found();
Found metal_found();
std::vector<Found> devices();

std::unique_ptr<Device> open(const std::string& name, bool single);     // "opencl", "cuda", "mps": Metal
std::string cuda_ptx(bool single);     // by NVRTC alone: shows that they compile where there is no card
std::string metal_text();              // the kernels as Metal is given them

/* The kernels of the extension, which gives this: KERNEL_WORDS and its own text, one for all compilers. */
extern const char* const KERNELS;

/* What the text may use beside REAL (float, double), WIDE (REAL has 64 bits), KERNEL, GLOBAL, FUNCTION (before what a kernel calls), R(0.5), a
   number as REAL has it, and AT, the number of the thread. A kernel's first argument is how many there are to be: threads past it (the last group is filled up) do nothing. */
#define KERNEL_WORDS R"(
#if defined(__CUDACC__)
#define KERNEL extern "C" __global__ void
#define GLOBAL
#define FUNCTION static __device__ inline
#define AT ((long)blockIdx.x * blockDim.x + threadIdx.x)
#elif defined(__METAL_VERSION__)
#define GLOBAL device
#define FUNCTION static inline
#define AT ((long)at_)
using metal::cos; using metal::exp; using metal::fabs; using metal::isnan; using metal::log; using metal::sin; using metal::sqrt;
FUNCTION float expm1(float x)
{
    float u = exp(x), less = u - 1;
    return u == 1 ? x : less == -1 ? -1 : less * x / log(u);
}
#else
#pragma OPENCL FP_CONTRACT ON
#if WIDE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
#define KERNEL __kernel void
#define GLOBAL __global
#define FUNCTION static inline
#define AT ((long)get_global_id(0))
#endif
#define R(number) ((REAL)(number))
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
