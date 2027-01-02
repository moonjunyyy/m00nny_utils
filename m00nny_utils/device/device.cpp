#include "device.h"

#include <stdexcept>

#include <dlfcn.h>

namespace m00nny::device {

Library::Library(const std::vector<std::string>& names, const char* what) : what(what)
{
    for (const std::string& name : names)
        if ((handle = dlopen(name.c_str(), RTLD_LAZY | RTLD_LOCAL))) return;
    throw std::runtime_error("there is no " + this->what + " here (" + names.front() + ")");
}

void* Library::symbol(const char* name) const
{
    void* found = dlsym(handle, name);
    if (!found) throw std::runtime_error(what + " has no " + name);
    return found;
}

std::unique_ptr<Device> open(const std::string& name, bool single)
{
    if (name == "opencl") return open_opencl(single);
    if (name == "cuda") return open_cuda(single);
    if (name == "mps") return open_metal(single);
    throw std::invalid_argument("no device is called " + name + ": cpu, opencl, cuda or mps");
}

std::vector<Found> devices()
{
    std::vector<Found> all;
    const struct { const char* kind; Found (*found)(); } kinds[] = {{"opencl", opencl_found}, {"cuda", cuda_found}, {"mps", metal_found}};
    for (const auto& one : kinds)
    {
        Found found;
        try { found = one.found(); }
        catch (const std::exception& error) { found.why = error.what(); }
        found.kind = one.kind;
        all.push_back(found);
    }
    return all;
}

} // namespace m00nny::device
