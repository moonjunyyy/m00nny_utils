#include "device/python.h"
#include "engine.h"

using namespace m00nny::blocks;
using namespace m00nny::device;

/* m00nny_utils.blocks._blocks: what blocks/solver.py calls. */
namespace {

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

static PyMethodDef Blocks_functions[] =
{
    {"multiply", (PyCFunction)Blocks_multiply, METH_VARARGS, "A block matrix times a vector, on the processor."},
    {"solve",    (PyCFunction)(void(*)(void))Blocks_solve, METH_VARARGS | METH_KEYWORDS, "x of x - F1 F2 .. x = b: (bytes of x, steps, cycles, what is left over)."},
    {"devices",  (PyCFunction)Device_devices,  METH_NOARGS,  "(kind, name, why not, whether it is a graphics card, whether it has 64-bit numbers) of OpenCL and CUDA here."},
    {"cuda_ptx", (PyCFunction)Device_cuda_ptx, METH_O,       "The CUDA kernels as PTX, compiled by NVRTC; needs no card."},
    {"metal_text", (PyCFunction)Device_metal_text, METH_NOARGS, "The kernels as Metal is given them."},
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
