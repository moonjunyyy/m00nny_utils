#include "device/python.h"
#include "solid.h"

/* m00nny_utils.simulator._solid: what files.py calls. */
namespace {

using namespace m00nny::device;

/* (triangles [n][3][3] in 0 .. 1 of each axis, nx, ny, nz) -> bytes [nx][ny][nz], 1 inside. */
PyObject*
Solid_voxels
(PyObject *, PyObject *args)
{
    PyObject* object;
    int n[3];
    if (!PyArg_ParseTuple(args, "Oiii", &object, &n[0], &n[1], &n[2])) return NULL;
    return guarded([&]
    {
        const Array triangles(object, "d", 3);
        if (triangles.view.shape[1] != 3 || triangles.view.shape[2] != 3 || n[0] < 1 || n[1] < 1 || n[2] < 1) throw std::invalid_argument("triangles are [n][3][3]");
        PyObject* out = PyByteArray_FromStringAndSize(NULL, static_cast<Py_ssize_t>(n[0]) * n[1] * n[2]);
        if (!out) throw PythonError();
        const LibM00nnyNoGILScope without;
        m00nny::simulator::voxels(static_cast<const double*>(triangles.view.buf), triangles.view.shape[0], n, reinterpret_cast<unsigned char*>(PyByteArray_AS_STRING(out)));
        return out;
    });
}

/* (points [n][2] in pixels, y downward, where each outline begins [m], width, height, by parity or by winding) -> bytes [height][width]. */
PyObject*
Solid_fill
(PyObject *, PyObject *args)
{
    PyObject *points_object, *starts_object;
    int width, height, parity;
    if (!PyArg_ParseTuple(args, "OOiip", &points_object, &starts_object, &width, &height, &parity)) return NULL;
    return guarded([&]
    {
        const Array points(points_object, "d", 2), starts(starts_object, "i", 1);
        if (points.view.shape[1] != 2 || width < 1 || height < 1) throw std::invalid_argument("points are [n][2]");
        PyObject* out = PyByteArray_FromStringAndSize(NULL, static_cast<Py_ssize_t>(width) * height);
        if (!out) throw PythonError();
        const LibM00nnyNoGILScope without;
        m00nny::simulator::fill(static_cast<const double*>(points.view.buf), points.view.shape[0], static_cast<const int*>(starts.view.buf), starts.view.shape[0],
                        width, height, parity != 0, reinterpret_cast<unsigned char*>(PyByteArray_AS_STRING(out)));
        return out;
    });
}

/* (bytes [height][width], not 0 where something is) -> bytes, 1 where it is or is shut in by it: a drawing's outline becomes its silhouette. */
PyObject*
Solid_shut
(PyObject *, PyObject *object)
{
    return guarded([&]
    {
        const Array marks(object, "B", 2);
        PyObject* out = PyByteArray_FromStringAndSize(NULL, marks.view.len);
        if (!out) throw PythonError();
        const LibM00nnyNoGILScope without;
        m00nny::simulator::shut(static_cast<const unsigned char*>(marks.view.buf), static_cast<int>(marks.view.shape[1]), static_cast<int>(marks.view.shape[0]),
                        reinterpret_cast<unsigned char*>(PyByteArray_AS_STRING(out)));
        return out;
    });
}

PyMethodDef Solid_functions[] =
{
    {"voxels", (PyCFunction)Solid_voxels, METH_VARARGS, "What lies inside a surface of triangles."},
    {"fill",   (PyCFunction)Solid_fill,   METH_VARARGS, "What lies inside outlines."},
    {"shut",   (PyCFunction)Solid_shut,   METH_O,       "The silhouette of a drawing."},
    {NULL, NULL, 0, NULL} /* sentinel */
};

PyModuleDef Solid_Module =
{
    .m_base    = PyModuleDef_HEAD_INIT,
    .m_name    = "_solid",
    .m_doc     = "What is solid, from a surface, outlines or a drawing",
    .m_size    = -1,
    .m_methods = Solid_functions,
};

} // namespace

PyMODINIT_FUNC
PyInit__solid
(void)
{
    return LibM00nnyCreateModule(&Solid_Module);
}
