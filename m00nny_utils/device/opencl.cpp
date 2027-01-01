#include "device.h"

#include <map>
#include <mutex>
#include <stdexcept>

/* OpenCL 1.2 through the system's loader (libOpenCL), without its headers: only what is used is declared here. */
namespace m00nny::device {

namespace {

using Handle = void*;       // cl_platform_id, cl_device_id, cl_context, cl_command_queue, cl_program, cl_kernel, cl_mem
using Int = std::int32_t;
using UInt = std::uint32_t;
using Bits = std::uint64_t;

constexpr UInt PLATFORM_NAME = 0x0902, DEVICE_NAME = 0x102B, DEVICE_DOUBLE = 0x1032, DEVICE_TYPE = 0x1000, PROGRAM_BUILD_LOG = 0x1183, YES = 1;
constexpr Bits DEVICE_GPU = 1 << 2, DEVICE_ALL = 0xFFFFFFFF, READ_WRITE = 1;

struct Api
{
    Library library{{"libOpenCL.so.1", "libOpenCL.so", "/System/Library/Frameworks/OpenCL.framework/OpenCL"}, "OpenCL"};
    Int (*GetPlatformIDs)(UInt, Handle*, UInt*);
    Int (*GetDeviceIDs)(Handle, Bits, UInt, Handle*, UInt*);
    Int (*GetDeviceInfo)(Handle, UInt, std::size_t, void*, std::size_t*);
    Handle (*CreateContext)(const std::intptr_t*, UInt, const Handle*, void (*)(const char*, const void*, std::size_t, void*), void*, Int*);
    Handle (*CreateCommandQueue)(Handle, Handle, Bits, Int*);
    Handle (*CreateProgramWithSource)(Handle, UInt, const char**, const std::size_t*, Int*);
    Int (*BuildProgram)(Handle, UInt, const Handle*, const char*, void (*)(Handle, void*), void*);
    Int (*GetProgramBuildInfo)(Handle, Handle, UInt, std::size_t, void*, std::size_t*);
    Handle (*CreateKernel)(Handle, const char*, Int*);
    Int (*SetKernelArg)(Handle, UInt, std::size_t, const void*);
    Handle (*CreateBuffer)(Handle, Bits, std::size_t, void*, Int*);
    Int (*EnqueueWriteBuffer)(Handle, Handle, UInt, std::size_t, std::size_t, const void*, UInt, const Handle*, Handle*);
    Int (*EnqueueReadBuffer)(Handle, Handle, UInt, std::size_t, std::size_t, void*, UInt, const Handle*, Handle*);
    Int (*EnqueueNDRangeKernel)(Handle, Handle, UInt, const std::size_t*, const std::size_t*, const std::size_t*, UInt, const Handle*, Handle*);
    Int (*Finish)(Handle);
    Int (*ReleaseMemObject)(Handle);
    Int (*ReleaseKernel)(Handle);
    Int (*ReleaseCommandQueue)(Handle);

    Api()
    {
#define FIND(name) library.find(name, "cl" #name);
        FIND(GetPlatformIDs) FIND(GetDeviceIDs) FIND(GetDeviceInfo) FIND(CreateContext) FIND(CreateCommandQueue)
        FIND(CreateProgramWithSource) FIND(BuildProgram) FIND(GetProgramBuildInfo) FIND(CreateKernel) FIND(SetKernelArg)
        FIND(CreateBuffer) FIND(EnqueueWriteBuffer) FIND(EnqueueReadBuffer) FIND(EnqueueNDRangeKernel) FIND(Finish)
        FIND(ReleaseMemObject) FIND(ReleaseKernel) FIND(ReleaseCommandQueue)
#undef FIND
    }
};

const Api& api() { static const Api found; return found; }

void demand(Int status, const char* what)
{
    if (status) throw std::runtime_error(std::string("OpenCL: ") + what + " failed (" + std::to_string(status) + ")");
}

/* The first graphics card, or else the first device of any kind; the context and the kernels of each precision, made once. */
struct Shared
{
    Handle device = nullptr, context = nullptr;
    std::string name;
    bool doubles = false, card = false;
    std::mutex mutex;
    Handle programs[2] = {nullptr, nullptr};

    Shared()
    {
        UInt count = 0;
        const Int status = api().GetPlatformIDs(0, nullptr, &count);
        if (status || !count) throw std::runtime_error("OpenCL has no platform here (no driver is installed for it)");
        std::vector<Handle> platforms(count);
        demand(api().GetPlatformIDs(count, platforms.data(), nullptr), "clGetPlatformIDs");
        for (const Bits kind : {DEVICE_GPU, DEVICE_ALL})
            for (const Handle platform : platforms)
                if (!device && (api().GetDeviceIDs(platform, kind, 1, &device, nullptr) != 0)) device = nullptr;
        if (!device) throw std::runtime_error("OpenCL has no device here");
        char text[256] = "";
        api().GetDeviceInfo(device, DEVICE_NAME, sizeof text - 1, text, nullptr);
        name = text;
        Bits able = 0;
        doubles = api().GetDeviceInfo(device, DEVICE_DOUBLE, sizeof able, &able, nullptr) == 0 && able != 0;
        Bits type = 0;
        card = api().GetDeviceInfo(device, DEVICE_TYPE, sizeof type, &type, nullptr) == 0 && (type & DEVICE_GPU);
        Int error = 0;
        context = api().CreateContext(nullptr, 1, &device, nullptr, nullptr, &error);
        demand(error, "clCreateContext");
    }

    Handle program(bool single)
    {
        std::lock_guard<std::mutex> lock(mutex);
        Handle& made = programs[single];
        if (made) return made;
        if (!single && !doubles) throw std::runtime_error(name + " has no 64-bit numbers: ask for 32-bit steps");
        Int error = 0;
        const char* source = KERNELS;
        const Handle next = api().CreateProgramWithSource(context, 1, &source, nullptr, &error);
        demand(error, "clCreateProgramWithSource");
        if (api().BuildProgram(next, 1, &device, single ? "-DREAL=float -DWIDE=0 -cl-single-precision-constant" : "-DREAL=double -DWIDE=1", nullptr, nullptr))
        {
            std::string log(16384, '\0');
            api().GetProgramBuildInfo(next, device, PROGRAM_BUILD_LOG, log.size() - 1, log.data(), nullptr);
            throw std::runtime_error(std::string("OpenCL cannot compile the kernels: ") + log.c_str());
        }
        return made = next;
    }
};

Shared& shared() { static Shared one; return one; }

class ClBuffer : public Buffer
{
public:
    explicit ClBuffer(std::size_t bytes)
    {
        Int error = 0;
        memory = api().CreateBuffer(shared().context, READ_WRITE, bytes, nullptr, &error);
        demand(error, "clCreateBuffer");
    }
    ~ClBuffer() override { api().ReleaseMemObject(memory); }
    Argument argument() const override { return Argument::of(memory); }
    Handle memory = nullptr;
};

class ClDevice : public Device
{
public:
    explicit ClDevice(bool single) : program(shared().program(single))
    {
        Int error = 0;
        queue = api().CreateCommandQueue(shared().context, shared().device, 0, &error);
        demand(error, "clCreateCommandQueue");
    }
    ~ClDevice() override
    {
        api().Finish(queue);
        for (const auto& [name, kernel] : kernels) api().ReleaseKernel(kernel);
        api().ReleaseCommandQueue(queue);
    }
    std::unique_ptr<Buffer> buffer(std::size_t bytes) override { return std::make_unique<ClBuffer>(bytes); }
    void write(const Buffer& to, std::size_t offset, const void* from, std::size_t bytes) override
    {
        demand(api().EnqueueWriteBuffer(queue, static_cast<const ClBuffer&>(to).memory, YES, offset, bytes, from, 0, nullptr, nullptr), "clEnqueueWriteBuffer");
    }
    using Device::read;
    void read(const Buffer& from, std::size_t offset, void* to, std::size_t bytes) override
    {
        demand(api().EnqueueReadBuffer(queue, static_cast<const ClBuffer&>(from).memory, YES, offset, bytes, to, 0, nullptr, nullptr), "clEnqueueReadBuffer");
    }
    void run(const char* name, std::int64_t count, const std::vector<Argument>& arguments) override
    {
        Handle& kernel = kernels[name];     // of this object alone: a kernel keeps its arguments
        if (!kernel)
        {
            Int error = 0;
            kernel = api().CreateKernel(program, name, &error);
            demand(error, name);
        }
        for (std::size_t i = 0; i < arguments.size(); i++)
            demand(api().SetKernelArg(kernel, static_cast<UInt>(i), arguments[i].size, arguments[i].bytes), name);
        auto size = static_cast<std::size_t>(count);
        // a processor does a group of them in one thread and keeps what each has of its own on that thread's stack: few at a time
        constexpr std::size_t FEW = 16;
        const bool few = !shared().card;
        if (few) size = (size + FEW - 1) / FEW * FEW;
        demand(api().EnqueueNDRangeKernel(queue, kernel, 1, nullptr, &size, few ? &FEW : nullptr, 0, nullptr, nullptr), name);
    }

private:
    Handle program, queue = nullptr;
    std::map<std::string, Handle> kernels;
};

} // namespace

std::unique_ptr<Device> open_opencl(bool single) { return std::make_unique<ClDevice>(single); }
Found opencl_found() { return {"opencl", shared().name, "", shared().card, shared().doubles}; }

} // namespace m00nny::device
