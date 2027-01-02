/* Stands for the Objective-C run-time, Foundation, CoreGraphics and Metal where there is no Mac (test_metal.py): the messages that device/metal.cpp sends are taken up as those would, the kernels'
text is compiled as the C++ that it is, and every thread runs on the processor. For x86-64 alone: a structure of three numbers comes on the stack, whatever is before it. */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <unistd.h>

using Count = unsigned long;
struct Size { Count x, y, z; };
struct Thing
{
    std::string kind, text;
    int held = 1;
    void* memory = nullptr;                     // of a buffer, a library, a function
    Thing* of = nullptr;
    void* given[32] = {};
    unsigned char numbers[32][8] = {};
    int many = 0;
    bool done = false;
};
namespace {
constexpr int MOST = 32;
Thing* make(const char* kind, const std::string& text = "") { Thing* one = new Thing; one->kind = kind, one->text = text; return one; }
[[noreturn]] void wrong(const std::string& what) { std::fprintf(stderr, "fake Metal: %s\n", what.c_str()); std::abort(); }

const char* const SHIM = R"(
#pragma once
#include <cmath>
#define __METAL_VERSION__ 300
#define kernel extern "C" __attribute__((visibility("default")))
#define device
#define constant const
#define thread
namespace metal { using std::cos; using std::exp; using std::fabs; using std::isnan; using std::log; using std::sin; using std::sqrt; }
template <typename T, typename F> T as_type(F from) { static_assert(sizeof(T) == sizeof(F)); T to; __builtin_memcpy(&to, &from, sizeof to); return to; }
using uint = unsigned;
)";

Thing* compiled(const std::string& text, void** error)
{
    char folder[] = "/tmp/fake_metal_XXXXXX";
    const std::string at = mkdtemp(folder);
    std::ofstream(at + "/metal_stdlib") << SHIM;
    std::ofstream(at + "/kernels.cpp") << text;
    const std::string line = "g++ -std=c++17 -O1 -ffp-contract=off -Wno-attributes -fPIC -shared -I" + at + " " + at + "/kernels.cpp -o " + at + "/kernels.so 2> " + at + "/said";
    void* library = std::system(line.c_str()) == 0 ? dlopen((at + "/kernels.so").c_str(), RTLD_NOW | RTLD_LOCAL) : nullptr;
    if (library) { Thing* one = make("library"); one->memory = library; return one; }
    std::ifstream said(at + "/said");
    *error = make("error", std::string(std::istreambuf_iterator<char>(said), {}));
    return nullptr;
}
}

extern "C" {
void* objc_getClass(const char* name) { static std::map<std::string, Thing*> all; Thing*& one = all[name]; if (!one) one = make("class", name); return one; }
void* sel_registerName(const char* name) { static std::set<std::string> all; return const_cast<char*>(all.insert(name).first->c_str()); }
void* objc_autoreleasePoolPush() { return nullptr; }
void objc_autoreleasePoolPop(void*) {}
void* MTLCreateSystemDefaultDevice() { return make("device", "a fake"); }

void* objc_msgSend(Thing* to, const char* name, void* a, void* b, void* c, void*, Size all, Size group)
{
    const std::string what = name;
    if (!to) return nullptr;
    const auto is = [&](const char* kind, const char* said) { if (what != said) return false; if (to->kind != kind) wrong(to->kind + " is told " + what); return true; };
    if (what == "retain") { to->held++; return to; }
    if (what == "release") { if (--to->held < 0) wrong(to->kind + " is released once too often"); return nullptr; }
    if (is("class", "stringWithUTF8String:")) return make("string", static_cast<const char*>(a));
    if (is("class", "alloc")) return make("options");
    if (what == "init") return to;
    if (is("options", "setFastMathEnabled:")) return nullptr;
    if (is("string", "UTF8String")) return const_cast<char*>(to->text.c_str());
    if (is("error", "localizedDescription")) return make("string", to->text);
    if (is("device", "name")) return make("string", to->text);
    if (is("device", "newLibraryWithSource:options:error:")) return compiled(static_cast<Thing*>(a)->text, static_cast<void**>(c));
    if (is("library", "newFunctionWithName:"))
    {
        void* found = dlsym(to->memory, static_cast<Thing*>(a)->text.c_str());
        if (!found) return nullptr;
        Thing* one = make("function");
        one->memory = found;
        return one;
    }
    if (is("device", "newComputePipelineStateWithFunction:error:")) { Thing* one = make("pipeline"); one->memory = static_cast<Thing*>(a)->memory; return one; }
    if (is("pipeline", "maxTotalThreadsPerThreadgroup")) return reinterpret_cast<void*>(Count{512});
    if (is("device", "newBufferWithLength:options:")) { Thing* one = make("buffer"); one->memory = std::calloc(reinterpret_cast<Count>(a) + 64, 1); return one; }
    if (is("buffer", "contents")) return to->memory;
    if (is("device", "newCommandQueue")) return make("queue");
    if (is("queue", "commandBuffer")) return make("list");
    if (is("list", "computeCommandEncoder")) { Thing* one = make("encoder"); one->of = to; return one; }
    if (is("encoder", "setComputePipelineState:")) { to->memory = static_cast<Thing*>(a)->memory, to->many = 0; return nullptr; }
    if (is("encoder", "setBuffer:offset:atIndex:"))
    {
        if (static_cast<Thing*>(a)->kind != "buffer") wrong("no buffer is given as one");
        const Count at = reinterpret_cast<Count>(c);
        to->given[at] = static_cast<char*>(static_cast<Thing*>(a)->memory) + reinterpret_cast<Count>(b), to->many = static_cast<int>(at) + 1;
        return nullptr;
    }
    if (is("encoder", "setBytes:length:atIndex:"))
    {
        const Count at = reinterpret_cast<Count>(c);
        std::memcpy(to->numbers[at], a, reinterpret_cast<Count>(b)), to->given[at] = to->numbers[at], to->many = static_cast<int>(at) + 1;
        return nullptr;
    }
    if (is("encoder", "dispatchThreads:threadsPerThreadgroup:"))
    {
        if (to->done || group.x < 1 || group.x > 512 || all.y != 1 || all.z != 1) wrong("so many threads cannot be");
        if (to->many > MOST - 1) wrong("too many arguments");
        // after its arguments a kernel has the number of the thread
        using F = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*);
        void* p[MOST];
        std::memcpy(p, to->given, sizeof p);
        for (Count t = 0; t < all.x; t++)
        {
            p[to->many] = reinterpret_cast<void*>(t);
            reinterpret_cast<F>(to->memory)(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15], p[16], p[17], p[18], p[19], p[20], p[21], p[22], p[23]);
        }
        return nullptr;
    }
    if (is("encoder", "endEncoding")) { to->done = to->of->done = true; return nullptr; }
    if (is("list", "commit")) { if (!to->done) wrong("the list is given while it is written"); return nullptr; }
    if (is("list", "waitUntilCompleted") || is("list", "error")) return nullptr;
    wrong(to->kind + " does not know " + what);
}
}
