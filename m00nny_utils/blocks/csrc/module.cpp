#include "common/common.h"
#include "common/macros.h"

#include <cstring>
#include <memory>
#include <stdexcept>

#include "engine.h"

using namespace m00nny::blocks;

/* m00nny_utils.blocks._blocks: what blocks/solver.py calls. */
namespace {

struct PythonError {};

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

std::vector<Complex> numbers_of(PyObject* object)
{
    const Array array(object, "Zd", 1);
    const auto* first = static_cast<const Complex*>(array.view.buf);
    return {first, first + array.view.shape[0]};
}

PyObject* bytes_of(const std::vector<Complex>& numbers)
{
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(numbers.data()), static_cast<Py_ssize_t>(numbers.size() * sizeof(Complex)));
}

// (rows, columns, row_stride, column_stride, bank, entries). `kept` holds the banks for as long as they are read.
BlockMatrix matrix_of(PyObject* item, std::vector<std::unique_ptr<Array>>& kept)
{
    BlockMatrix matrix;
    long long rows, columns;
    PyObject *bank_object, *entries_object;
    if (!PyArg_ParseTuple(item, "LLiiOO", &rows, &columns, &matrix.row_stride, &matrix.column_stride, &bank_object, &entries_object)) throw PythonError();
    matrix.rows = rows, matrix.columns = columns;
    kept.push_back(std::make_unique<Array>(bank_object, "Zd", 3));
    const Array& bank = *kept.back();
    const Array entries(entries_object, "i", 2);
    if (entries.view.shape[1] != 3) throw std::invalid_argument("an entry is row, column, block");
    matrix.height = static_cast<int>(bank.view.shape[1]), matrix.width = static_cast<int>(bank.view.shape[2]);
    matrix.bank = static_cast<const Complex*>(bank.view.buf);
    matrix.bank_size = bank.view.len / static_cast<Py_ssize_t>(sizeof(Complex));
    const auto* places = static_cast<const Entry*>(entries.view.buf);
    matrix.entries.assign(places, places + entries.view.shape[0]);
    return matrix;
}

} // namespace

extern "C" {

static PyObject*
Blocks_multiply
(PyObject *, PyObject *args)
{
    PyObject *item, *x_object;
    int threads;
    if (!PyArg_ParseTuple(args, "OOi", &item, &x_object, &threads)) return NULL;
    return guarded([&]
    {
        std::vector<std::unique_ptr<Array>> kept;
        const BlockMatrix matrix = matrix_of(item, kept);
        const std::vector<Complex> x = numbers_of(x_object);
        std::vector<Complex> y;
        {
            const LibM00nnyNoGILScope without;
            matrix.check();
            if (static_cast<std::int64_t>(x.size()) != matrix.columns) throw std::invalid_argument("the vector does not fit the matrix");
            y = multiply(matrix, x, threads);
        }
        return bytes_of(y);
    });
}

static PyObject*
Blocks_solve
(PyObject *, PyObject *args, PyObject *kwds)
{
    static const char* names[] = {"factors", "b", "device", "single", "threads", "restart", "cycles", "tolerance", NULL};
    PyObject *list, *b_object;
    const char* device = "cpu";
    int single = 0;
    Options options;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!O|spiiid", const_cast<char**>(names), &PyTuple_Type, &list, &b_object, &device, &single,
                                     &options.threads, &options.restart, &options.cycles, &options.tolerance)) return NULL;
    return guarded([&]
    {
        options.device = device;
        options.single = single != 0;
        std::vector<std::unique_ptr<Array>> kept;
        std::vector<BlockMatrix> factors;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(list); i++) factors.push_back(matrix_of(PyTuple_GET_ITEM(list, i), kept));
        const std::vector<Complex> b = numbers_of(b_object);
        Outcome outcome;
        {
            const LibM00nnyNoGILScope without;
            outcome = solve(factors, b, options);
        }
        return Py_BuildValue("Niid", bytes_of(outcome.x), outcome.steps, outcome.cycles, outcome.left);
    });
}

static PyObject*
Blocks_devices
(PyObject *, PyObject *)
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
            PyObject* item = Py_BuildValue("sss", one.kind.c_str(), one.name.c_str(), one.why.c_str());
            if (!list || !item || PyList_Append(list, item) < 0) { Py_XDECREF(item); Py_XDECREF(list); return NULL; }
            Py_DECREF(item);
        }
        return list;
    });
}

static PyObject*
Blocks_cuda_ptx
(PyObject *, PyObject *single)
{
    return guarded([&] { return PyUnicode_FromString(cuda_ptx(PyObject_IsTrue(single) == 1).c_str()); });
}

static PyMethodDef Blocks_functions[] =
{
    {"multiply", (PyCFunction)Blocks_multiply, METH_VARARGS, "A block matrix times a vector, on the processor."},
    {"solve",    (PyCFunction)(void(*)(void))Blocks_solve, METH_VARARGS | METH_KEYWORDS, "x of x - F1 F2 .. x = b: (bytes of x, steps, cycles, what is left over)."},
    {"devices",  (PyCFunction)Blocks_devices,  METH_NOARGS,  "(kind, name, why not) of OpenCL and CUDA here."},
    {"cuda_ptx", (PyCFunction)Blocks_cuda_ptx, METH_O,       "The CUDA kernels as PTX, compiled by NVRTC; needs no card."},
    {NULL, NULL, 0, NULL} /* sentinel */
};

static PyModuleDef Blocks_Module =
{
    .m_base    = PyModuleDef_HEAD_INIT,
    .m_name    = "_blocks",
    .m_doc     = "Matrices of dense blocks, and GMRES with them on the processor, OpenCL or CUDA",
    .m_size    = -1,
    .m_methods = Blocks_functions,
};

PyMODINIT_FUNC
PyInit__blocks
(void)
{
    return LibM00nnyCreateModule(&Blocks_Module);
}

} // extern "C"
