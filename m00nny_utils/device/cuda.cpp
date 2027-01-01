#include "device.h"

#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>

/*
CUDA through the driver's library (libcuda), the kernels compiled by NVRTC (libnvrtc, of the toolkit or of the wheels
torch brings): neither nvcc nor a header at build time. Only what is used is declared here.
*/
namespace m00nny::device {

namespace {

using Pointer = unsigned long long;     // CUdeviceptr
constexpr int CAPABILITY_MAJOR = 75, CAPABILITY_MINOR = 76, GROUP = 256;

struct Compiler
{
    Library library;
    const char* (*GetErrorString)(int);
    int (*CreateProgram)(void**, const char*, const char*, int, const char* const*, const char* const*);
    int (*CompileProgram)(void*, int, const char* const*);
    int (*GetPTXSize)(void*, std::size_t*);
    int (*GetPTX)(void*, char*);
    int (*GetProgramLogSize)(void*, std::size_t*);
    int (*GetProgramLog)(void*, char*);
    int (*DestroyProgram)(void**);

    static std::vector<std::string> names()
    {
        std::vector<std::string> all;
        if (const char* given = std::getenv("LIBM00NNY_NVRTC")) all.push_back(given);     // where it is, when it is not on the loader's path
        for (const char* name : {"libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2"}) all.push_back(name);
        return all;
    }

    Compiler() : library(names(), "NVRTC, CUDA's run-time compiler,")
    {
#define FIND(name) library.find(name, "nvrtc" #name);
        FIND(GetErrorString) FIND(CreateProgram) FIND(CompileProgram) FIND(GetPTXSize) FIND(GetPTX)
        FIND(GetProgramLogSize) FIND(GetProgramLog) FIND(DestroyProgram)
#undef FIND
    }

    // architecture: such as compute_86; empty: the compiler's own oldest
    std::string ptx(bool single, const std::string& architecture) const
    {
        void* program = nullptr;
        if (const int error = CreateProgram(&program, KERNELS, "kernels.cu", 0, nullptr, nullptr))
            throw std::runtime_error(std::string("NVRTC: ") + GetErrorString(error));
        const std::string target = "--gpu-architecture=" + architecture;
        std::vector<const char*> options{single ? "-DREAL=float" : "-DREAL=double", single ? "-DWIDE=0" : "-DWIDE=1"};
        if (!architecture.empty()) options.push_back(target.c_str());
        std::string text;
        std::size_t size = 0;
        const int error = CompileProgram(program, static_cast<int>(options.size()), options.data());
        if (error)
        {
            GetProgramLogSize(program, &size);
            text.resize(size + 1);
            GetProgramLog(program, text.data());
            text = std::string(GetErrorString(error)) + ": " + text.c_str();
        }
        else
        {
            GetPTXSize(program, &size);
            text.resize(size);
            GetPTX(program, text.data());
        }
        DestroyProgram(&program);
        if (error) throw std::runtime_error("NVRTC cannot compile the kernels: " + text);
        return text;
    }
};

const Compiler& compiler() { static const Compiler found; return found; }

struct Driver
{
    Library library{{"libcuda.so.1", "libcuda.so"}, "CUDA driver"};
    int (*Init)(unsigned);
    int (*GetErrorName)(int, const char**);
    int (*DeviceGetCount)(int*);
    int (*DeviceGet)(int*, int);
    int (*DeviceGetName)(char*, int, int);
    int (*DeviceGetAttribute)(int*, int, int);
    int (*DevicePrimaryCtxRetain)(void**, int);
    int (*CtxPushCurrent)(void*);
    int (*CtxPopCurrent)(void**);
    int (*CtxSynchronize)();
    int (*ModuleLoadData)(void**, const void*);
    int (*ModuleGetFunction)(void**, void*, const char*);
    int (*MemAlloc)(Pointer*, std::size_t);
    int (*MemFree)(Pointer);
    int (*MemcpyHtoD)(Pointer, const void*, std::size_t);
    int (*MemcpyDtoH)(void*, Pointer, std::size_t);
    int (*LaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);

    Driver()
    {
#define FIND(name) library.find(name, "cu" #name);
#define FIND_2(name) library.find(name, "cu" #name "_v2");
        FIND(Init) FIND(GetErrorName) FIND(DeviceGetCount) FIND(DeviceGet) FIND(DeviceGetName) FIND(DeviceGetAttribute)
        FIND(DevicePrimaryCtxRetain) FIND_2(CtxPushCurrent) FIND_2(CtxPopCurrent) FIND(CtxSynchronize) FIND(ModuleLoadData)
        FIND(ModuleGetFunction) FIND_2(MemAlloc) FIND_2(MemFree) FIND_2(MemcpyHtoD) FIND_2(MemcpyDtoH) FIND(LaunchKernel)
#undef FIND
#undef FIND_2
    }
};

const Driver& cuda() { static const Driver found; return found; }

void demand(int status, const char* what)
{
    if (!status) return;
    const char* name = nullptr;
    cuda().GetErrorName(status, &name);
    throw std::runtime_error(std::string("CUDA: ") + what + " failed (" + (name ? name : std::to_string(status).c_str()) + ")");
}

/* The first card's own context (the one torch uses too) and the kernels of each precision, made once. */
struct Shared
{
    int device = 0;
    void* context = nullptr;
    std::string name, architecture;
    std::mutex mutex;
    void* modules[2] = {nullptr, nullptr};

    Shared()
    {
        demand(cuda().Init(0), "cuInit");
        int count = 0;
        demand(cuda().DeviceGetCount(&count), "cuDeviceGetCount");
        if (!count) throw std::runtime_error("CUDA has no device here");
        demand(cuda().DeviceGet(&device, 0), "cuDeviceGet");
        char text[256] = "";
        demand(cuda().DeviceGetName(text, sizeof text, device), "cuDeviceGetName");
        name = text;
        int major = 0, minor = 0;
        demand(cuda().DeviceGetAttribute(&major, CAPABILITY_MAJOR, device), "cuDeviceGetAttribute");
        demand(cuda().DeviceGetAttribute(&minor, CAPABILITY_MINOR, device), "cuDeviceGetAttribute");
        architecture = "compute_" + std::to_string(major) + std::to_string(minor);
        demand(cuda().DevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
    }

    void* module(bool single)       // with the context current
    {
        std::lock_guard<std::mutex> lock(mutex);
        void*& made = modules[single];
        if (made) return made;
        std::string ptx;
        try { ptx = compiler().ptx(single, architecture); }
        catch (const std::runtime_error&) { ptx = compiler().ptx(single, ""); }     // a card newer than the compiler: the driver translates
        demand(cuda().ModuleLoadData(&made, ptx.c_str()), "cuModuleLoadData");
        return made;
    }
};

Shared& shared() { static Shared one; return one; }

/* The card's context, current for a scope: the calls come from whatever thread solves. */
struct Current
{
    Current() { demand(cuda().CtxPushCurrent(shared().context), "cuCtxPushCurrent"); }
    ~Current() { void* before = nullptr; cuda().CtxPopCurrent(&before); }
    Current(const Current&) = delete;
};

class CudaBuffer : public Buffer
{
public:
    explicit CudaBuffer(std::size_t bytes)
    {
        const Current current;
        demand(cuda().MemAlloc(&pointer, bytes), "cuMemAlloc");
    }
    ~CudaBuffer() override { const Current current; cuda().MemFree(pointer); }
    Argument argument() const override { return Argument::of(pointer); }
    Pointer pointer = 0;
};

class CudaDevice : public Device
{
public:
    explicit CudaDevice(bool single) { const Current current; module = shared().module(single); }
    ~CudaDevice() override { const Current current; cuda().CtxSynchronize(); }
    std::unique_ptr<Buffer> buffer(std::size_t bytes) override { return std::make_unique<CudaBuffer>(bytes); }
    void write(const Buffer& to, std::size_t offset, const void* from, std::size_t bytes) override
    {
        const Current current;
        demand(cuda().MemcpyHtoD(static_cast<const CudaBuffer&>(to).pointer + offset, from, bytes), "cuMemcpyHtoD");
    }
    using Device::read;
    void read(const Buffer& from, std::size_t offset, void* to, std::size_t bytes) override
    {
        const Current current;
        demand(cuda().MemcpyDtoH(to, static_cast<const CudaBuffer&>(from).pointer + offset, bytes), "cuMemcpyDtoH");
    }
    void run(const char* name, std::int64_t count, const std::vector<Argument>& arguments) override
    {
        const Current current;
        void*& function = functions[name];
        if (!function) demand(cuda().ModuleGetFunction(&function, module, name), name);
        std::vector<void*> places;
        for (const Argument& argument : arguments) places.push_back(const_cast<unsigned char*>(argument.bytes));
        const auto groups = static_cast<unsigned>((count + GROUP - 1) / GROUP);
        if (groups) demand(cuda().LaunchKernel(function, groups, 1, 1, GROUP, 1, 1, 0, nullptr, places.data(), nullptr), name);
    }

private:
    void* module = nullptr;
    std::map<std::string, void*> functions;
};

} // namespace

std::unique_ptr<Device> open_cuda(bool single) { return std::make_unique<CudaDevice>(single); }
Found cuda_found()
{
    compiler();                                 // without it nothing can be done here
    return {"cuda", shared().name, "", true, true};
}
std::string cuda_ptx(bool single) { return compiler().ptx(single, ""); }

} // namespace m00nny::device
