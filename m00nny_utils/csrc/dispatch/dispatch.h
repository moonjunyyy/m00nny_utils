#ifndef LIBM00NNY_DISPATCH_H
#define LIBM00NNY_DISPATCH_H

#include "common/torch_common.h"
#include "common/common.h"
#include "common/macros.h"
#include "common/pyarg.h"

/*
Rules on aten ops at the dispatcher, in C++ (torch/substitution/aten.py uses it).

install() registers a kernel for aten::scaled_dot_product_attention at the Autograd key of every backend (they go
before the op's CompositeImplicitAutograd kernel) and at CompositeExplicitAutograd (calls outside autograd, as under
inference_mode). While no rule is active on the calling thread (enter() / exit_() count them), the kernel calls the
op's own composite (at::native::scaled_dot_product_attention) and nothing else runs. With one active, it takes the
GIL and hands the call to the Python handler (set_handler), which answers it with the rule (and may call sdpa(), the
composite itself). The composite's ops are dispatched as usual, so autograd records what a rule adds.
uninstall() takes the registrations away.
*/

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus
#define PY_SSIZE_T_CLEAN

PyObject* dispatch_install (PyObject *self, PyObject *args);
PyObject* dispatch_uninstall (PyObject *self, PyObject *args);
PyObject* dispatch_installed (PyObject *self, PyObject *args);
PyObject* dispatch_set_handler (PyObject *self, PyObject *args, PyObject *kwds);
PyObject* dispatch_enter (PyObject *self, PyObject *args);
PyObject* dispatch_exit (PyObject *self, PyObject *args);
PyObject* dispatch_sdpa (PyObject *self, PyObject *args, PyObject *kwds);

#ifdef __cplusplus
}
#endif // __cplusplus

static PyMethodDef dispatch_methods[] = {
    {"install", (PyCFunction)dispatch_install, METH_NOARGS, "Register the C++ kernel of aten::scaled_dot_product_attention"},
    {"uninstall", (PyCFunction)dispatch_uninstall, METH_NOARGS, "Take the registrations away"},
    {"installed", (PyCFunction)dispatch_installed, METH_NOARGS, "Whether the kernel is registered"},
    {"set_handler", (PyCFunction)dispatch_set_handler, METH_VARARGS | METH_KEYWORDS, "The Python callable a call goes to while a rule is active"},
    {"enter", (PyCFunction)dispatch_enter, METH_NOARGS, "A rule is active on this thread (counted)"},
    {"exit_", (PyCFunction)dispatch_exit, METH_NOARGS, "One active rule less on this thread"},
    {"sdpa", (PyCFunction)dispatch_sdpa, METH_VARARGS | METH_KEYWORDS, "aten::scaled_dot_product_attention's own composite"},
    {NULL, NULL, 0, NULL}
};

static PyModuleDef Dispatch_Module = {
    .m_base = PyModuleDef_HEAD_INIT,
    .m_name = "dispatch",
    .m_doc  = "Rules on aten ops at the dispatcher",
    .m_size = -1,
    .m_methods = dispatch_methods,
};

PyMODINIT_FUNC PyInit_dispatch(void);

#endif // LIBM00NNY_DISPATCH_H
