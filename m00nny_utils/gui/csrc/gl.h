#ifndef LIBM00NNY_GUI_GL_H
#define LIBM00NNY_GUI_GL_H

#include <cstddef>
#include <map>
#include <string>
#include <vector>

/*
OpenGL (3.3 core or ES 3.0) without a header or a library at build time: only the driver's own library, found when
the first function is needed. The same functions then serve an off-screen context (EGL) and a GtkGLArea.
*/
namespace m00nny::gui {

namespace gl {

constexpr unsigned
    COLOR_BUFFER_BIT = 0x4000, TRIANGLES = 4, BLEND = 0x0BE2, FLOAT = 0x1406, UNSIGNED_BYTE = 0x1401, VERSION = 0x1F02,
    ONE = 1, ONE_MINUS_SRC_ALPHA = 0x0303, FUNC_ADD = 0x8006, MAX = 0x8008,
    MAX_TEXTURE_SIZE = 0x0D33, UNPACK_ALIGNMENT = 0x0CF5, PACK_ALIGNMENT = 0x0D05, VIEWPORT = 0x0BA2,
    FRAGMENT_SHADER = 0x8B30, VERTEX_SHADER = 0x8B31, COMPILE_STATUS = 0x8B81, LINK_STATUS = 0x8B82,
    TEXTURE_2D = 0x0DE1, TEXTURE0 = 0x84C0, NEAREST = 0x2600, CLAMP_TO_EDGE = 0x812F,
    TEXTURE_MAG_FILTER = 0x2800, TEXTURE_MIN_FILTER = 0x2801, TEXTURE_WRAP_S = 0x2802, TEXTURE_WRAP_T = 0x2803,
    FRAMEBUFFER = 0x8D40, COLOR_ATTACHMENT0 = 0x8CE0, FRAMEBUFFER_COMPLETE = 0x8CD5, FRAMEBUFFER_BINDING = 0x8CA6,
    ARRAY_BUFFER = 0x8892, STREAM_DRAW = 0x88E0,
    RED = 0x1903, RGB = 0x1907, RGBA = 0x1908, R8 = 0x8229, RGBA8 = 0x8058, RGB32F = 0x8815;

// name, result, arguments
#define LIBM00NNY_GL_FUNCTIONS(X) \
    X(GetError, unsigned, (void)) \
    X(GetString, const unsigned char*, (unsigned)) \
    X(GetIntegerv, void, (unsigned, int*)) \
    X(ClearColor, void, (float, float, float, float)) \
    X(Clear, void, (unsigned)) \
    X(Viewport, void, (int, int, int, int)) \
    X(Enable, void, (unsigned)) \
    X(Disable, void, (unsigned)) \
    X(BlendFunc, void, (unsigned, unsigned)) \
    X(BlendEquation, void, (unsigned)) \
    X(CreateShader, unsigned, (unsigned)) \
    X(ShaderSource, void, (unsigned, int, const char* const*, const int*)) \
    X(CompileShader, void, (unsigned)) \
    X(DeleteShader, void, (unsigned)) \
    X(GetShaderiv, void, (unsigned, unsigned, int*)) \
    X(GetShaderInfoLog, void, (unsigned, int, int*, char*)) \
    X(CreateProgram, unsigned, (void)) \
    X(AttachShader, void, (unsigned, unsigned)) \
    X(LinkProgram, void, (unsigned)) \
    X(UseProgram, void, (unsigned)) \
    X(DeleteProgram, void, (unsigned)) \
    X(GetProgramiv, void, (unsigned, unsigned, int*)) \
    X(GetProgramInfoLog, void, (unsigned, int, int*, char*)) \
    X(GetUniformLocation, int, (unsigned, const char*)) \
    X(Uniform1i, void, (int, int)) \
    X(Uniform1fv, void, (int, int, const float*)) \
    X(Uniform2fv, void, (int, int, const float*)) \
    X(Uniform3fv, void, (int, int, const float*)) \
    X(Uniform4fv, void, (int, int, const float*)) \
    X(GenVertexArrays, void, (int, unsigned*)) \
    X(BindVertexArray, void, (unsigned)) \
    X(DeleteVertexArrays, void, (int, const unsigned*)) \
    X(GenBuffers, void, (int, unsigned*)) \
    X(BindBuffer, void, (unsigned, unsigned)) \
    X(BufferData, void, (unsigned, std::ptrdiff_t, const void*, unsigned)) \
    X(DeleteBuffers, void, (int, const unsigned*)) \
    X(EnableVertexAttribArray, void, (unsigned)) \
    X(VertexAttribPointer, void, (unsigned, int, unsigned, unsigned char, int, const void*)) \
    X(BindAttribLocation, void, (unsigned, unsigned, const char*)) \
    X(DrawArrays, void, (unsigned, int, int)) \
    X(GenTextures, void, (int, unsigned*)) \
    X(BindTexture, void, (unsigned, unsigned)) \
    X(DeleteTextures, void, (int, const unsigned*)) \
    X(ActiveTexture, void, (unsigned)) \
    X(TexParameteri, void, (unsigned, unsigned, int)) \
    X(TexImage2D, void, (unsigned, int, int, int, int, int, unsigned, unsigned, const void*)) \
    X(PixelStorei, void, (unsigned, int)) \
    X(GenFramebuffers, void, (int, unsigned*)) \
    X(BindFramebuffer, void, (unsigned, unsigned)) \
    X(DeleteFramebuffers, void, (int, const unsigned*)) \
    X(FramebufferTexture2D, void, (unsigned, unsigned, unsigned, unsigned, int)) \
    X(CheckFramebufferStatus, unsigned, (unsigned)) \
    X(ReadPixels, void, (int, int, int, int, unsigned, unsigned, void*))

#define X(name, result, arguments) extern result (*name) arguments;
LIBM00NNY_GL_FUNCTIONS(X)
#undef X

// Finds the functions, once; needs no current context. Throws std::runtime_error when there is no driver library.
void load();
// Throws when the last calls left an error.
void check(const char* what);

} // namespace gl

/* A shader program, made in the current context. The sources carry no #version: the context's own is put before them. */
class Program
{
public:
    // attributes: the names of the vertex attributes, in the order of their locations
    Program(const char* vertex, const char* fragment, const std::vector<const char*>& attributes = {});
    ~Program();
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    void use() const;
    void set(const char* name, int value);
    void set(const char* name, float value);
    void set(const char* name, const float* values, int width, int count = 1);   // vectors of `width`
    void texture(const char* name, int unit, unsigned texture);

private:
    int location(const char* name);
    unsigned id = 0;
    std::map<std::string, int> locations;
};

// One triangle over the viewport; `uv` runs 0..1 across it from the lower left corner. Draw 3 vertices, no attribute.
extern const char* const FULLSCREEN_VERTEX;

/* A picture to draw into. The framebuffer bound before is bound again when the scope of `bind` ends. */
class Framebuffer
{
public:
    Framebuffer(int width, int height, unsigned internal = gl::RGBA8, unsigned format = gl::RGBA);
    ~Framebuffer();
    Framebuffer(const Framebuffer&) = delete;
    Framebuffer& operator=(const Framebuffer&) = delete;

    class Bound
    {
    public:
        explicit Bound(const Framebuffer& target);
        ~Bound();
        Bound(const Bound&) = delete;
    private:
        int before = 0, viewport[4] = {0, 0, 0, 0};
    };

    std::vector<unsigned char> read() const;   // RGBA, the top row first; while bound
    const int width, height;
    unsigned texture = 0;

private:
    unsigned id = 0;
};

/* A context without a window or a display (EGL), current while the object lives. */
class OffscreenContext
{
public:
    OffscreenContext();
    ~OffscreenContext();
    OffscreenContext(const OffscreenContext&) = delete;
private:
    void* display = nullptr;
    void* context = nullptr;
};

} // namespace m00nny::gui
#endif // LIBM00NNY_GUI_GL_H
