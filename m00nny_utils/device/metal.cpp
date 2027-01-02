#include "device.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>

/*
Metal, the graphics of a Mac, through the Objective-C run-time alone: no header and no compiler of Apple's at build time. It has no 64-bit numbers.
Its language is C++ where a pointer says what memory it is of, and a kernel where each argument lies, so the kernels' text is rewritten for it (metal_text).
*/
namespace m00nny::device {

namespace {

using Id = void*;
using Count = unsigned long;                    // NSUInteger
struct Size { Count x, y, z; };                 // MTLSize

struct Api
{
    // where they are, or what stands for all three (tests/fake_metal.cpp)
    static std::vector<std::string> at(const char* path) { const char* given = std::getenv("LIBM00NNY_METAL"); return {given ? given : path}; }
    Library runtime{at("/usr/lib/libobjc.A.dylib"), "Objective-C run-time"};
    Library foundation{at("/System/Library/Frameworks/Foundation.framework/Foundation"), "Foundation"};
    Library graphics{at("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"), "CoreGraphics"};     // without it a program of the command line is given no device
    Library metal{at("/System/Library/Frameworks/Metal.framework/Metal"), "Metal"};
    Id (*getClass)(const char*);
    Id (*registerName)(const char*);
    void* (*poolPush)();
    void (*poolPop)(void*);
    void* msgSend;
    Id (*CreateSystemDefaultDevice)();

    Api()
    {
        runtime.find(getClass, "objc_getClass"), runtime.find(registerName, "sel_registerName");
        runtime.find(poolPush, "objc_autoreleasePoolPush"), runtime.find(poolPop, "objc_autoreleasePoolPop");
        msgSend = runtime.symbol("objc_msgSend");
        metal.find(CreateSystemDefaultDevice, "MTLCreateSystemDefaultDevice");
    }
};

const Api& api() { static const Api found; return found; }

template <typename R = Id, typename... A>
R send(Id to, const char* what, A... arguments)
{
    return reinterpret_cast<R (*)(Id, Id, A...)>(api().msgSend)(to, api().registerName(what), arguments...);
}

struct Pool
{
    void* pool = api().poolPush();
    Pool() = default;
    ~Pool() { api().poolPop(pool); }
    Pool(const Pool&) = delete;
};

Id text_of(const std::string& text) { return send(api().getClass("NSString"), "stringWithUTF8String:", text.c_str()); }
std::string read_text(Id text) { const char* found = text ? send<const char*>(text, "UTF8String") : nullptr; return found ? found : ""; }
std::string why(Id error) { return error ? read_text(send(error, "localizedDescription")) : "it does not say why"; }

bool of_name(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }

/* The names that a text gives to what it makes by `typedef struct { .. } Name;`. */
std::set<std::string> types_of(const std::string& text)
{
    std::set<std::string> all = {"REAL", "BITS", "int", "long", "short", "float"};
    for (std::size_t at = 0; (at = text.find("typedef struct", at)) != std::string::npos;)
    {
        const std::size_t end = text.find('}', at), stop = text.find(';', end);
        std::string name = text.substr(end + 1, stop - end - 1);
        name.erase(std::remove_if(name.begin(), name.end(), [](char c) { return !of_name(c); }), name.end());
        all.insert(name), at = stop;
    }
    return all;
}

/* One argument of a kernel: memory of the device, or a number that all threads are given. */
std::string argument_of(std::string one, int number)
{
    while (!one.empty() && std::isspace(static_cast<unsigned char>(one.front()))) one.erase(0, 1);
    const std::string where = " [[buffer(" + std::to_string(number) + ")]]";
    if (one.find('*') != std::string::npos) return one + where;
    std::size_t name = one.size();
    while (name && of_name(one[name - 1])) name--;
    return "constant " + one.substr(0, name) + "&" + one.substr(name) + where;
}

/* The first device and the kernels, made once. */
struct Shared
{
    Id device = nullptr, library = nullptr;
    std::string name;
    std::mutex mutex;
    std::map<std::string, Id> kernels;

    Shared()
    {
        const Pool pool;
        device = api().CreateSystemDefaultDevice();
        if (!device) throw std::runtime_error("Metal has no device here");
        name = read_text(send(device, "name"));
    }

    Id kernel(const char* what)
    {
        std::lock_guard<std::mutex> lock(mutex);
        Id error = nullptr;
        if (!library)
        {
            const Id options = send(send(api().getClass("MTLCompileOptions"), "alloc"), "init");
            send<void>(options, "setFastMathEnabled:", static_cast<signed char>(0));        // what is no number has to stay none
            library = send(device, "newLibraryWithSource:options:error:", text_of(metal_text()), options, &error);
            send<void>(options, "release");
            if (!library) throw std::runtime_error("Metal cannot compile the kernels: " + why(error));
        }
        Id& made = kernels[what];
        if (made) return made;
        const Id function = send(library, "newFunctionWithName:", text_of(what));
        if (!function) throw std::runtime_error(std::string("Metal: there is no kernel ") + what);
        made = send(device, "newComputePipelineStateWithFunction:error:", function, &error);
        send<void>(function, "release");
        if (!made) throw std::runtime_error(std::string("Metal: ") + what + ": " + why(error));
        return made;
    }
};

Shared& shared() { static Shared one; return one; }

class MetalBuffer : public Buffer
{
public:
    explicit MetalBuffer(std::size_t bytes) : memory(send(shared().device, "newBufferWithLength:options:", static_cast<Count>(bytes), Count{0}))      // 0: the processor sees it too
    {
        if (!memory) throw std::runtime_error("Metal has no room for " + std::to_string(bytes) + " bytes");
    }
    ~MetalBuffer() override { send<void>(memory, "release"); }      // what still works with it holds it
    Argument argument() const override { Argument one = Argument::of(memory); one.memory = true; return one; }
    unsigned char* bytes() const { return static_cast<unsigned char*>(send<void*>(memory, "contents")); }
    Id memory;
};

/* What is run is put down in one list, one after another, and the card is given that when something of it is asked for. */
class MetalDevice : public Device
{
public:
    MetalDevice() : queue(send(shared().device, "newCommandQueue"))
    {
        if (!queue) throw std::runtime_error("Metal gives no command queue");
    }
    ~MetalDevice() override
    {
        try { finish(); } catch (const std::exception&) {}
        send<void>(queue, "release");
    }
    std::unique_ptr<Buffer> buffer(std::size_t bytes) override { return std::make_unique<MetalBuffer>(bytes); }
    void write(const Buffer& to, std::size_t offset, const void* from, std::size_t bytes) override
    {
        finish();
        std::memcpy(static_cast<const MetalBuffer&>(to).bytes() + offset, from, bytes);
    }
    using Device::read;
    void read(const Buffer& from, std::size_t offset, void* to, std::size_t bytes) override
    {
        finish();
        std::memcpy(to, static_cast<const MetalBuffer&>(from).bytes() + offset, bytes);
    }
    void run(const char* name, std::int64_t count, const std::vector<Argument>& arguments) override
    {
        if (count < 1) return;
        const Pool pool;
        const Id kernel = shared().kernel(name);
        if (!list)
        {
            list = send(send(queue, "commandBuffer"), "retain");
            encoder = send(send(list, "computeCommandEncoder"), "retain");
        }
        send<void>(encoder, "setComputePipelineState:", kernel);
        for (std::size_t i = 0; i < arguments.size(); i++)
        {
            const Argument& one = arguments[i];
            if (one.memory)
            {
                Id memory;
                std::memcpy(&memory, one.bytes, sizeof memory);
                send<void>(encoder, "setBuffer:offset:atIndex:", memory, Count{0}, static_cast<Count>(i));
            }
            else send<void>(encoder, "setBytes:length:atIndex:", static_cast<const void*>(one.bytes), static_cast<Count>(one.size), static_cast<Count>(i));
        }
        const Count all = static_cast<Count>(count), most = send<Count>(kernel, "maxTotalThreadsPerThreadgroup");
        send<void>(encoder, "dispatchThreads:threadsPerThreadgroup:", Size{all, 1, 1}, Size{std::min({all, most, Count{256}}), 1, 1});
        if (++many == 1000) finish();
    }

private:
    void finish()
    {
        if (!list) return;
        const Pool pool;
        send<void>(encoder, "endEncoding"), send<void>(list, "commit"), send<void>(list, "waitUntilCompleted");
        const Id error = send(list, "error");
        const std::string said = error ? why(error) : "";
        send<void>(encoder, "release"), send<void>(list, "release");
        list = encoder = nullptr, many = 0;
        if (error) throw std::runtime_error("Metal: the kernels were broken off: " + said);
    }
    Id queue, list = nullptr, encoder = nullptr;
    int many = 0;
};

} // namespace

std::string metal_text()
{
    const std::string text = KERNELS;
    const std::set<std::string> types = types_of(text);
    std::string out = "#include <metal_stdlib>\n#define REAL float\n#define WIDE 0\n";
    std::string before, earlier;                // the two names before this one, if nothing but a space or a `*` stands between
    std::size_t from = 0;                       // where in `out` the name `before` begins
    for (std::size_t at = 0; at < text.size();)
    {
        if (text[at] == '#' || text.compare(at, 2, "//") == 0)      // a line that stays as it is
        {
            std::size_t end = text.find('\n', at);
            while (text[at] == '#' && end != std::string::npos && text[end - 1] == '\\') end = text.find('\n', end + 1);
            end = end == std::string::npos ? text.size() : end;
            out += text.substr(at, end - at), at = end, before = earlier = "";
            continue;
        }
        if (!of_name(text[at]))
        {
            if (!std::isspace(static_cast<unsigned char>(text[at]))) before = earlier = "";
            out += text[at++];
            continue;
        }
        std::size_t end = at;
        while (end < text.size() && of_name(text[end])) end++;
        const std::string name = text.substr(at, end - at);
        if (name == "KERNEL")
        {
            const std::size_t open = text.find('(', end), close = text.find(')', open);
            out += "kernel void" + text.substr(end, open - end) + "(";
            int number = 0;
            for (std::size_t one = open + 1; one < close; number++)
            {
                const std::size_t stop = std::min(text.find(',', one), close);
                out += argument_of(text.substr(one, stop - one), number) + ", ", one = stop + 1;
            }
            out += "uint at_ [[thread_position_in_grid]])", at = close + 1, before = earlier = "";
            continue;
        }
        std::size_t star = end;
        while (star < text.size() && std::isspace(static_cast<unsigned char>(text[star]))) star++;
        const bool points = types.count(name) && star < text.size() && text[star] == '*';
        const bool constant = before == "const";
        if (points && (constant ? earlier : before) != "GLOBAL")
        {
            if (constant) out.insert(from, "thread ");
            else out += "thread ";
        }
        from = out.size(), out += name, earlier = before, before = name, at = end;
    }
    return out;
}

std::unique_ptr<Device> open_metal(bool single)
{
    if (!single) throw std::runtime_error(shared().name + " has no 64-bit numbers: ask for 32-bit steps");
    return std::make_unique<MetalDevice>();
}
Found metal_found() { return {"mps", shared().name, "", true, false}; }

} // namespace m00nny::device
