#include "gl.h"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>

#include <dlfcn.h>

namespace m00nny::gui {

namespace {

std::string hex(unsigned value)
{
    char text[16];
    std::snprintf(text, sizeof text, "0x%04x", value);
    return text;
}

struct Driver
{
    std::vector<void*> libraries;
    void* (*egl_address)(const char*) = nullptr;

    Driver()
    {
#ifdef __APPLE__
        const char* const names[] = {"/System/Library/Frameworks/OpenGL.framework/OpenGL"};
#else
        const char* const names[] = {"libEGL.so.1", "libGL.so.1", "libGLESv2.so.2"};
#endif
        for (const char* name : names)
            if (void* library = dlopen(name, RTLD_LAZY | RTLD_LOCAL)) libraries.push_back(library);
        if (libraries.empty()) throw std::runtime_error("no OpenGL library was found");
        egl_address = reinterpret_cast<void* (*)(const char*)>(symbol("eglGetProcAddress"));
    }

    void* symbol(const char* name) const
    {
        for (void* library : libraries)
            if (void* address = dlsym(library, name)) return address;
        return nullptr;
    }

    void* address(const char* name) const
    {
        if (egl_address)
            if (void* found = egl_address(name)) return found;
        return symbol(name);
    }
};

const Driver& driver()
{
    static const Driver found;   // tried again at the next call when it threw
    return found;
}

} // namespace

namespace gl {

#define X(name, result, arguments) result (*name) arguments = nullptr;
LIBM00NNY_GL_FUNCTIONS(X)
#undef X

void load()
{
    static std::once_flag once;
    std::call_once(once, []
    {
        const Driver& from = driver();
#define X(name, result, arguments) \
        name = reinterpret_cast<result (*) arguments>(from.address("gl" #name)); \
        if (!name) throw std::runtime_error("the OpenGL driver has no gl" #name);
        LIBM00NNY_GL_FUNCTIONS(X)
#undef X
    });
}

void check(const char* what)
{
    if (const unsigned error = GetError()) throw std::runtime_error("OpenGL error " + hex(error) + " in " + what);
}

} // namespace gl

const char* const FULLSCREEN_VERTEX = R"(
out vec2 uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    uv = p;
    gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
)";

// ── Program ──────────────────────────────────────────────────────────────

Program::Program(const char* vertex, const char* fragment, const std::vector<const char*>& attributes)
{
    gl::load();
    const char* version = reinterpret_cast<const char*>(gl::GetString(gl::VERSION));
    if (!version) throw std::runtime_error("no OpenGL context is current");
    const char* head = std::strncmp(version, "OpenGL ES", 9) == 0
        ? "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n"
        : "#version 330 core\n";

    id = gl::CreateProgram();
    char log[2048] = "";
    int ok = 0;
    const struct { unsigned kind; const char* source; } parts[] = {{gl::VERTEX_SHADER, vertex}, {gl::FRAGMENT_SHADER, fragment}};
    for (const auto& part : parts)
    {
        const unsigned shader = gl::CreateShader(part.kind);
        const char* const sources[] = {head, part.source};
        gl::ShaderSource(shader, 2, sources, nullptr);
        gl::CompileShader(shader);
        gl::GetShaderiv(shader, gl::COMPILE_STATUS, &ok);
        if (!ok) gl::GetShaderInfoLog(shader, sizeof log, nullptr, log);
        else gl::AttachShader(id, shader);
        gl::DeleteShader(shader);   // it goes with the program
        if (!ok)
        {
            gl::DeleteProgram(id);
            throw std::runtime_error(std::string("shader: ") + log);
        }
    }
    for (std::size_t i = 0; i < attributes.size(); i++) gl::BindAttribLocation(id, static_cast<unsigned>(i), attributes[i]);
    gl::LinkProgram(id);
    gl::GetProgramiv(id, gl::LINK_STATUS, &ok);
    if (!ok)
    {
        gl::GetProgramInfoLog(id, sizeof log, nullptr, log);
        gl::DeleteProgram(id);
        throw std::runtime_error(std::string("shader program: ") + log);
    }
}

Program::~Program() { gl::DeleteProgram(id); }

void Program::use() const { gl::UseProgram(id); }

int Program::location(const char* name)
{
    const auto found = locations.find(name);
    if (found != locations.end()) return found->second;
    return locations[name] = gl::GetUniformLocation(id, name);
}

void Program::set(const char* name, int value) { gl::Uniform1i(location(name), value); }
void Program::set(const char* name, float value) { gl::Uniform1fv(location(name), 1, &value); }

void Program::set(const char* name, const float* values, int width, int count)
{
    void (*const setters[])(int, int, const float*) = {gl::Uniform1fv, gl::Uniform2fv, gl::Uniform3fv, gl::Uniform4fv};
    setters[width - 1](location(name), count, values);
}

void Program::texture(const char* name, int unit, unsigned texture)
{
    gl::ActiveTexture(gl::TEXTURE0 + unit);
    gl::BindTexture(gl::TEXTURE_2D, texture);
    set(name, unit);
}

// ── Framebuffer ──────────────────────────────────────────────────────────

Framebuffer::Framebuffer(int width, int height, unsigned internal, unsigned format) : width(width), height(height)
{
    int before = 0;
    gl::GetIntegerv(gl::FRAMEBUFFER_BINDING, &before);
    gl::GenTextures(1, &texture);
    gl::BindTexture(gl::TEXTURE_2D, texture);
    gl::TexImage2D(gl::TEXTURE_2D, 0, static_cast<int>(internal), width, height, 0, format, gl::UNSIGNED_BYTE, nullptr);
    gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST);
    gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST);
    gl::GenFramebuffers(1, &id);
    gl::BindFramebuffer(gl::FRAMEBUFFER, id);
    gl::FramebufferTexture2D(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, texture, 0);
    const unsigned status = gl::CheckFramebufferStatus(gl::FRAMEBUFFER);
    gl::BindFramebuffer(gl::FRAMEBUFFER, static_cast<unsigned>(before));
    if (status != gl::FRAMEBUFFER_COMPLETE)
    {
        gl::DeleteFramebuffers(1, &id);
        gl::DeleteTextures(1, &texture);
        throw std::runtime_error("the framebuffer is not complete (" + hex(status) + ")");
    }
}

Framebuffer::~Framebuffer()
{
    gl::DeleteFramebuffers(1, &id);
    gl::DeleteTextures(1, &texture);
}

Framebuffer::Bound::Bound(const Framebuffer& target)
{
    gl::GetIntegerv(gl::FRAMEBUFFER_BINDING, &before);
    gl::GetIntegerv(gl::VIEWPORT, viewport);
    gl::BindFramebuffer(gl::FRAMEBUFFER, target.id);
    gl::Viewport(0, 0, target.width, target.height);
}

Framebuffer::Bound::~Bound()
{
    gl::BindFramebuffer(gl::FRAMEBUFFER, static_cast<unsigned>(before));
    gl::Viewport(viewport[0], viewport[1], viewport[2], viewport[3]);
}

std::vector<unsigned char> Framebuffer::read() const
{
    const std::size_t row = static_cast<std::size_t>(width) * 4;
    std::vector<unsigned char> upward(row * height), pixels(row * height);
    gl::PixelStorei(gl::PACK_ALIGNMENT, 4);
    gl::ReadPixels(0, 0, width, height, gl::RGBA, gl::UNSIGNED_BYTE, upward.data());
    gl::check("Framebuffer.read");
    for (int y = 0; y < height; y++) std::memcpy(&pixels[row * y], &upward[row * (height - 1 - y)], row);
    return pixels;
}

// ── OffscreenContext ─────────────────────────────────────────────────────

namespace {

constexpr int
    EGL_SURFACELESS = 0x31DD, EGL_OPENGL = 0x30A2, EGL_OPENGL_ES = 0x30A0, EGL_OPENGL_BIT = 0x0008, EGL_OPENGL_ES3_BIT = 0x0040,
    EGL_RENDERABLE_TYPE = 0x3040, EGL_SURFACE_TYPE = 0x3033, EGL_NONE = 0x3038,
    EGL_MAJOR = 0x3098, EGL_MINOR = 0x30FB, EGL_PROFILE_MASK = 0x30FD, EGL_CORE_PROFILE = 0x1;

template <typename F>
F egl(const char* name)
{
    void* address = driver().symbol(name);
    if (!address) throw std::runtime_error(std::string("there is no EGL to draw without a window (") + name + ")");
    return reinterpret_cast<F>(address);
}

using MakeCurrent = unsigned (*)(void*, void*, void*, void*);

} // namespace

OffscreenContext::OffscreenContext()
{
    const auto get_error = egl<int (*)()>("eglGetError");
    const auto initialize = egl<unsigned (*)(void*, int*, int*)>("eglInitialize");
    const auto platform = reinterpret_cast<void* (*)(unsigned, void*, const int*)>(driver().address("eglGetPlatformDisplayEXT"));
    if (platform) display = platform(EGL_SURFACELESS, nullptr, nullptr);
    if (!display || !initialize(display, nullptr, nullptr))
    {
        display = egl<void* (*)(void*)>("eglGetDisplay")(nullptr);
        if (!display || !initialize(display, nullptr, nullptr))
            throw std::runtime_error("EGL gives no display (error " + hex(static_cast<unsigned>(get_error())) + ")");
    }
    const auto bind = egl<unsigned (*)(unsigned)>("eglBindAPI");
    const auto choose = egl<unsigned (*)(void*, const int*, void**, int, int*)>("eglChooseConfig");
    const auto create = egl<void* (*)(void*, void*, void*, const int*)>("eglCreateContext");
    const int desktop[] = {EGL_MAJOR, 3, EGL_MINOR, 3, EGL_PROFILE_MASK, EGL_CORE_PROFILE, EGL_NONE};
    const int embedded[] = {EGL_MAJOR, 3, EGL_MINOR, 0, EGL_NONE};
    const struct { int api, bit; const int* attributes; } wanted[] =
        {{EGL_OPENGL, EGL_OPENGL_BIT, desktop}, {EGL_OPENGL_ES, EGL_OPENGL_ES3_BIT, embedded}};
    for (const auto& one : wanted)
    {
        void* config = nullptr;
        int count = 0;
        const int need[] = {EGL_RENDERABLE_TYPE, one.bit, EGL_SURFACE_TYPE, 0, EGL_NONE};
        if (!bind(one.api) || !choose(display, need, &config, 1, &count) || count == 0) continue;
        context = create(display, config, nullptr, one.attributes);
        if (context) break;
    }
    if (!context)
        throw std::runtime_error("EGL gives neither OpenGL 3.3 nor ES 3.0 (error " + hex(static_cast<unsigned>(get_error())) + ")");
    if (!egl<MakeCurrent>("eglMakeCurrent")(display, nullptr, nullptr, context))
    {
        egl<unsigned (*)(void*, void*)>("eglDestroyContext")(display, context);
        throw std::runtime_error("the off-screen context cannot be made current");
    }
    gl::load();
}

OffscreenContext::~OffscreenContext()
{
    egl<MakeCurrent>("eglMakeCurrent")(display, nullptr, nullptr, nullptr);
    egl<unsigned (*)(void*, void*)>("eglDestroyContext")(display, context);
}

} // namespace m00nny::gui
