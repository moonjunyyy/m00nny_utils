#ifndef LIBM00NNY_DEVICE_PYTHON_H
#define LIBM00NNY_DEVICE_PYTHON_H

#include "common/common.h"
#include "common/macros.h"

#include <complex>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "device.h"

/* What the modules of the extensions share: arrays in, bytes out, errors, and which devices there are. */
namespace m00nny::device {

using Complex = std::complex<double>;

struct PythonError {};

/* What `act` throws, as the Python error it is. */
template <typename F>
PyObject* guarded(F&& act)
{
    try { return act(); }
    catch (const PythonError&) {}
    catch (const std::bad_alloc&) { PyErr_NoMemory(); }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); }
    return NULL;
}

/* An array seen through the buffer protocol: `format` as numpy writes it, rows one after another. */
struct Array
{
    Py_buffer view{};
    Array(PyObject* object, const char* format, int dimensions)
    {
        if (PyObject_GetBuffer(object, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0) throw PythonError();
        if (std::strcmp(view.format ? view.format : "B", format) == 0 && view.ndim == dimensions) return;
        PyBuffer_Release(&view);
        throw std::invalid_argument(std::string("an array of ") + format + " with " + std::to_string(dimensions) + " dimension(s) is needed");
    }
    ~Array() { PyBuffer_Release(&view); }
    Array(const Array&) = delete;
};

inline std::vector<Complex> numbers_of(PyObject* object)
{
    const Array array(object, "Zd", 1);
    const auto* first = static_cast<const Complex*>(array.view.buf);
    return {first, first + array.view.shape[0]};
}

inline PyObject* bytes_of(const std::vector<Complex>& numbers)
{
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(numbers.data()), static_cast<Py_ssize_t>(numbers.size() * sizeof(Complex)));
}

inline PyObject*
Device_devices(PyObject *, PyObject *)
{
    return guarded([]() -> PyObject*
    {
        std::vector<Found> all;
        {
            const LibM00nnyNoGILScope without;
            all = devices();
        }
        PyObject* list = PyList_New(0);
        for (const Found& one : all)
        {
            PyObject* item = Py_BuildValue("sssNN", one.kind.c_str(), one.name.c_str(), one.why.c_str(), PyBool_FromLong(one.card), PyBool_FromLong(one.doubles));
            if (!list || !item || PyList_Append(list, item) < 0) { Py_XDECREF(item); Py_XDECREF(list); return NULL; }
            Py_DECREF(item);
        }
        return list;
    });
}

inline PyObject*
Device_cuda_ptx(PyObject *, PyObject *single)
{
    return guarded([&] { return PyUnicode_FromString(cuda_ptx(PyObject_IsTrue(single) == 1).c_str()); });
}

inline PyObject*
Device_metal_text(PyObject *, PyObject *)
{
    return guarded([] { return PyUnicode_FromString(metal_text().c_str()); });
}

} // namespace m00nny::device
#endif // LIBM00NNY_DEVICE_PYTHON_H
