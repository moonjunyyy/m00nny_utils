#include "device/python.h"
#include "waves.h"

using namespace m00nny::device;
using m00nny::waves::Sum;

/* m00nny_utils.waves._waves: what waves/outgoing.py calls. */

static PyObject*
Waves_extent
(PyObject *, PyObject *args)
{
    PyObject *place_object, *centre_object;
    int threads;
    if (!PyArg_ParseTuple(args, "OOi", &place_object, &centre_object, &threads)) return NULL;
    return guarded([&]
    {
        const Array place(place_object, "d", 2), centre(centre_object, "d", 2);
        if (place.view.shape[1] != 2 || centre.view.shape[1] != 3) throw std::invalid_argument("places are x, y and centres x, y, R");
        double nearest = 0, farthest = 0;
        {
            const LibM00nnyNoGILScope without;
            m00nny::waves::extent(static_cast<const double*>(place.view.buf), place.view.shape[0], static_cast<const double*>(centre.view.buf),
                                  centre.view.shape[0], threads, &nearest, &farthest);
        }
        return Py_BuildValue("dd", nearest, farthest);
    });
}

static PyObject*
Waves_outgoing
(PyObject *, PyObject *args)
{
    PyObject *place_object, *centre_object, *wave_object, *table_object, *a_object;
    Sum sum;
    const char* name;
    int single, threads;
    if (!PyArg_ParseTuple(args, "OOOOOddspi", &place_object, &centre_object, &wave_object, &table_object, &a_object, &sum.first, &sum.cutoff,
                          &name, &single, &threads)) return NULL;
    return guarded([&]
    {
        const Array place(place_object, "d", 2), centre(centre_object, "d", 2), wave(wave_object, "d", 2), table(table_object, "d", 4), a(a_object, "Zd", 3);
        sum.places = place.view.shape[0], sum.centres = centre.view.shape[0];
        sum.waves = static_cast<int>(wave.view.shape[0]), sum.panels = static_cast<int>(table.view.shape[1]);
        sum.most = static_cast<int>(a.view.shape[2] / 2);
        if (place.view.shape[1] != 2 || centre.view.shape[1] != 3 || wave.view.shape[1] != 4 || table.view.shape[0] != sum.waves || !sum.panels
            || table.view.shape[2] != m00nny::waves::TERMS || table.view.shape[3] != 4 || a.view.shape[0] != sum.centres
            || a.view.shape[1] != sum.waves || a.view.shape[2] % 2 != 1 || !(sum.first > 0))
            throw std::invalid_argument("the arrays do not fit each other");
        sum.place = static_cast<const double*>(place.view.buf), sum.centre = static_cast<const double*>(centre.view.buf);
        sum.wave = static_cast<const double*>(wave.view.buf), sum.table = static_cast<const double*>(table.view.buf);
        sum.a = static_cast<const double*>(a.view.buf);
        PyObject* out = PyByteArray_FromStringAndSize(NULL, static_cast<Py_ssize_t>(sizeof(double) * 2) * sum.waves * sum.places);
        if (!out) throw PythonError();
        try
        {
            const LibM00nnyNoGILScope without;
            auto* to = reinterpret_cast<double*>(PyByteArray_AS_STRING(out));
            if (std::string(name) == "cpu") m00nny::waves::on_processor(sum, threads, to);
            else m00nny::waves::on_card(sum, name, single != 0, to);
        }
        catch (...) { Py_DECREF(out); throw; }
        return out;
    });
}

static PyMethodDef Waves_functions[] =
{
    {"extent",   (PyCFunction)Waves_extent,    METH_VARARGS, "(the least, the greatest) distance between a place and a centre."},
    {"outgoing", (PyCFunction)Waves_outgoing,  METH_VARARGS, "The sum, as a bytearray of complex numbers: [waves][places]."},
    {"devices",  (PyCFunction)Device_devices,  METH_NOARGS,  "(kind, name, why not, whether it is a graphics card, whether it has 64-bit numbers) of OpenCL and CUDA here."},
    {"cuda_ptx", (PyCFunction)Device_cuda_ptx, METH_O,       "The CUDA kernels as PTX, compiled by NVRTC; needs no card."},
    {"metal_text", (PyCFunction)Device_metal_text, METH_NOARGS, "The kernels as Metal is given them."},
    {NULL, NULL, 0, NULL} /* sentinel */
};

static PyModuleDef Waves_Module =
{
    .m_base    = PyModuleDef_HEAD_INIT,
    .m_name    = "_waves",
    .m_doc     = "Sums of outgoing cylinder waves on the processor, OpenCL or CUDA",
    .m_size    = -1,
    .m_methods = Waves_functions,
};

PyMODINIT_FUNC
PyInit__waves
(void)
{
    return LibM00nnyCreateModule(&Waves_Module);
}
