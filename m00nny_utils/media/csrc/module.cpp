#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "common/macros.h"
#include "numbers.h"
#include "source.h"

/*
    source, streams = open(path, "video" | "audio", still)
    data, shape = decode(source, stream, start, length, graph, still, channels, sample_rate, type, mean, std)
    data, shape = filter_picture(pixels, width, height, channels, graph, type, mean, std)

data is a bytearray of numbers of `type` (a code of the struct module: B b h i f d), so an array over it may be written to.
All of the work is done without the GIL.
*/
namespace {

using namespace m00nny::media;

constexpr const char* NAME = "m00nny_utils.media.source";

PyObject* raised()
{
    try { throw; }
    catch (const Missing& e) { PyErr_SetString(PyExc_FileNotFoundError, e.what()); }
    catch (const std::bad_alloc&) { PyErr_NoMemory(); }
    catch (const std::exception& e) { PyErr_SetString(PyExc_RuntimeError, e.what()); }
    return nullptr;
}

bool numbers(PyObject* given, std::vector<double>& to)
{
    PyObject* items = PySequence_Fast(given, "mean and std are sequences of numbers");
    if (!items) return false;
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(items); i++) to.push_back(PyFloat_AsDouble(PySequence_Fast_GET_ITEM(items, i)));
    Py_DECREF(items);
    return !PyErr_Occurred();
}

std::size_t size_of(int type)
{
    switch (type) { case 'B': case 'b': return 1; case 'h': return 2; case 'i': case 'f': return 4; case 'd': return 8; }
    return 0;
}

template <typename From>
void fill(int type, const From* in, char* out, std::size_t count, std::size_t channels, const Scale& scale)
{
    switch (type)
    {
        case 'B': convert(in, reinterpret_cast<std::uint8_t*>(out), count, channels, scale); break;
        case 'b': convert(in, reinterpret_cast<std::int8_t*>(out), count, channels, scale); break;
        case 'h': convert(in, reinterpret_cast<std::int16_t*>(out), count, channels, scale); break;
        case 'i': convert(in, reinterpret_cast<std::int32_t*>(out), count, channels, scale); break;
        case 'f': convert(in, reinterpret_cast<float*>(out), count, channels, scale); break;
        case 'd': convert(in, reinterpret_cast<double*>(out), count, channels, scale); break;
    }
}

/* What was decoded, as (bytearray of the type, shape). */
PyObject* give(const Decoded& got, bool sound, bool still, int type, const Scale& scale)
{
    const std::size_t channels = static_cast<std::size_t>(got.channels), width = sound ? 2 : 1, count = got.data.size() / width;
    if (scale.mean.size() != scale.std.size() || (scale.mean.size() > 1 && channels && scale.mean.size() != channels))
        return PyErr_Format(PyExc_ValueError, "mean and std are one number each, or one for each of the %d channels", got.channels);
    PyObject* data = PyByteArray_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(count * size_of(type)));
    if (!data) return nullptr;
    char* to = PyByteArray_AS_STRING(data);
    {
        LibM00nnyNoGILScope _free;
        if (sound) fill(type, reinterpret_cast<const std::int16_t*>(got.data.data()), to, count, channels, scale);
        else fill(type, got.data.data(), to, count, channels, scale);
    }
    if (sound) return Py_BuildValue("N(Li)", data, static_cast<long long>(got.count), got.channels);
    if (still) return Py_BuildValue("N(iii)", data, got.height, got.width, 3);
    return Py_BuildValue("N(Liii)", data, static_cast<long long>(got.count), got.height, got.width, 3);
}

bool scale_and_type(PyObject* mean, PyObject* deviation, int type, Scale& scale)
{
    if (!size_of(type)) { PyErr_SetString(PyExc_ValueError, "the type is one of B b h i f d"); return false; }
    return numbers(mean, scale.mean) && numbers(deviation, scale.std);
}

PyObject* describe(const Stream& s)
{
    PyObject* tags = PyDict_New();
    if (!tags) return nullptr;
    for (const auto& [key, value] : s.tags)
    {
        PyObject* text = PyUnicode_DecodeUTF8(value.data(), static_cast<Py_ssize_t>(value.size()), "replace");
        const int put = text ? PyDict_SetItemString(tags, key.c_str(), text) : -1;
        Py_XDECREF(text);
        if (put < 0) { Py_DECREF(tags); return nullptr; }
    }
    return Py_BuildValue("{s:s,s:i,s:i,s:N,s:i,s:i,s:d,s:L,s:N}", "codec", s.codec.c_str(), "width", s.width, "height", s.height,
                         "frame_rate", PyUnicode_FromFormat("%d/%d", s.rate.num, s.rate.den), "channels", s.channels,
                         "sample_rate", s.sample_rate, "duration", s.duration, "frames", static_cast<long long>(s.frames), "tags", tags);
}

PyObject* py_open(PyObject*, PyObject* args)
{
    PyObject* path = nullptr;
    const char* kind;
    int still;
    if (!PyArg_ParseTuple(args, "O&sp", PyUnicode_FSConverter, &path, &kind, &still)) return nullptr;
    const std::string name(PyBytes_AS_STRING(path), static_cast<std::size_t>(PyBytes_GET_SIZE(path))), what = kind;
    Py_DECREF(path);
    try
    {
        std::unique_ptr<Source> source;
        {
            LibM00nnyNoGILScope _free;
            source = std::make_unique<Source>(name, what == "audio" ? AVMEDIA_TYPE_AUDIO : AVMEDIA_TYPE_VIDEO, still);
            if (still && !source->streams().empty()) source->peek(0);
        }
        PyObject* streams = PyList_New(0);
        if (!streams) return nullptr;
        for (const Stream& s : source->streams())
        {
            PyObject* one = describe(s);
            const int put = one ? PyList_Append(streams, one) : -1;
            Py_XDECREF(one);
            if (put < 0) { Py_DECREF(streams); return nullptr; }
        }
        PyObject* held = PyCapsule_New(source.get(), NAME, [](PyObject* c) { delete static_cast<Source*>(PyCapsule_GetPointer(c, NAME)); });
        if (!held) { Py_DECREF(streams); return nullptr; }
        source.release();
        return Py_BuildValue("NN", held, streams);
    }
    catch (...) { return raised(); }
}

PyObject* py_decode(PyObject*, PyObject* args)
{
    PyObject *held, *mean, *deviation;
    int stream, still, channels, sample_rate, type;
    double start, length;
    const char* graph;
    if (!PyArg_ParseTuple(args, "OiddspiiCOO", &held, &stream, &start, &length, &graph, &still, &channels, &sample_rate, &type, &mean, &deviation))
        return nullptr;
    Source* source = static_cast<Source*>(PyCapsule_GetPointer(held, NAME));
    Scale scale;
    if (!source || !scale_and_type(mean, deviation, type, scale)) return nullptr;
    if (stream < 0 || static_cast<std::size_t>(stream) >= source->streams().size())
        return PyErr_Format(PyExc_IndexError, "there is no stream %d", stream);
    try
    {
        Decoded got;
        {
            LibM00nnyNoGILScope _free;
            got = source->decode(stream, start, length, graph, still, channels, sample_rate);
        }
        return give(got, source->streams()[static_cast<std::size_t>(stream)].channels > 0, still, type, scale);
    }
    catch (...) { return raised(); }
}

PyObject* py_filter_picture(PyObject*, PyObject* args)
{
    Py_buffer pixels;
    PyObject *mean, *deviation;
    int width, height, channels, type;
    const char* graph;
    if (!PyArg_ParseTuple(args, "y*iiisCOO", &pixels, &width, &height, &channels, &graph, &type, &mean, &deviation)) return nullptr;
    struct Release { Py_buffer* b; ~Release() { PyBuffer_Release(b); } } _release{&pixels};
    Scale scale;
    if (!scale_and_type(mean, deviation, type, scale)) return nullptr;
    if (width <= 0 || height <= 0 || (channels != 1 && channels != 3) || pixels.len != static_cast<Py_ssize_t>(width) * height * channels)
        return PyErr_Format(PyExc_ValueError, "a picture of %d x %d with %d channels is not %zd bytes, or has not 1 or 3 channels",
                            width, height, channels, pixels.len);
    try
    {
        Decoded got;
        {
            LibM00nnyNoGILScope _free;
            got = filter_picture(static_cast<const std::uint8_t*>(pixels.buf), width, height, channels, graph);
        }
        return give(got, false, true, type, scale);
    }
    catch (...) { return raised(); }
}

PyMethodDef METHODS[] = {
    {"open", py_open, METH_VARARGS, "open(path, kind, still) -> (source, streams)"},
    {"decode", py_decode, METH_VARARGS,
     "decode(source, stream, start, length, graph, still, channels, sample_rate, type, mean, std) -> (bytearray, shape)"},
    {"filter_picture", py_filter_picture, METH_VARARGS,
     "filter_picture(pixels, width, height, channels, graph, type, mean, std) -> (bytearray, shape)"},
    {nullptr, nullptr, 0, nullptr}};

PyModuleDef MODULE = {PyModuleDef_HEAD_INIT, "_media", "Pictures, video and sound through the FFmpeg libraries.", -1, METHODS,
                      nullptr, nullptr, nullptr, nullptr};

} // namespace

PyMODINIT_FUNC PyInit__media()
{
    // what goes wrong is raised; the remarks FFmpeg makes beside that would fill the terminal
    if (av_log_get_level() > AV_LOG_ERROR) av_log_set_level(AV_LOG_FATAL);
    return LibM00nnyCreateModule(&MODULE);
}
