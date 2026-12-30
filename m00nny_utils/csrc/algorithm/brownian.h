#ifndef LIBM00NNY_BROWNIAN_H
#define LIBM00NNY_BROWNIAN_H

#include "common/common.h"
#include "common/macros.h"
#include "common/pyarg.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace m00nny {

/*
A Brownian path, known where it has been looked at.

It is looked at in any order: what is drawn follows the law of the path given everything known of it, and a time looked at
before gives the same state again. After the last known time the path walks on; between two known times it is a bridge.
Each element of the state gathers the variance std^2 in a unit of time, on its own.

Many paths at once, each with its own times: the first axes of `start` are those of `time` (none when time is a number,
and then the whole tensor is one path); the axes after them are the state.

All the times asked for together are drawn together. With F a free walk over the known and the asked times,
    X(t) = X(l) + F(t) - F(l) - (t - l) / (r - l) * [F(r) - F(l) - (X(r) - X(l))],
l the last known time at or before t, r the next known one after it; where there is no r the last term is absent.
That is the law of the path given its known states, for any number of times between the same two.
*/
class BrownianPath
{
public:
    // std: one number (no axes), or of a shape that broadcasts to that of start. No generator: torch's own of the device.
    BrownianPath(const torch::Tensor& start, const torch::Tensor& time, const torch::Tensor& std,
                 std::optional<at::Generator> generator);

    // times: [*paths, n], or one for each path ([*paths] or a number), in any order, not before the first known time.
    // Returns [*paths, n, *shape], or [*paths, *shape]. remember = false: what is drawn does not become known.
    torch::Tensor at(const torch::Tensor& times, bool remember);

    // From here on the state at this time is this one. The time must not be known yet.
    void pin(const torch::Tensor& time, const torch::Tensor& state);

    torch::Tensor known_times() const;      // [*paths, known], ascending
    torch::Tensor known_states() const;     // [*paths, known, *shape]

private:
    torch::Tensor times_;                   // [path, known], float64
    torch::Tensor states_;                  // [path, known, element], in the dtype of start
    torch::Tensor std_;                     // no axes, or [path, 1, element]
    std::vector<int64_t> paths_, shape_;    // the axes of the paths, and of the state
    std::optional<at::Generator> generator_;

    torch::Tensor clock(const torch::Tensor& times, const char* name) const;                        // -> [path, n], float64
    std::vector<int64_t> outer(std::optional<int64_t> n) const;                                     // [*paths, (n,) *shape]
};

// The Python object: Python makes it of zeros, and __init__ puts the path in.
struct Brownian
{
    PyObject_HEAD;
    std::unique_ptr<BrownianPath> path;
};
} // namespace m00nny

PyObject* Brownian_new        (PyTypeObject *type, PyObject *args, PyObject *kwds);
int       Brownian_init       (m00nny::Brownian *self, PyObject *args, PyObject *kwds);
void      Brownian_dealloc    (m00nny::Brownian *self);
PyObject* Brownian_repr       (m00nny::Brownian *self);
PyObject* Brownian_at         (m00nny::Brownian *self, PyObject *args, PyObject *kwds);
PyObject* Brownian_pin        (m00nny::Brownian *self, PyObject *args, PyObject *kwds);
PyObject* Brownian_get_times  (m00nny::Brownian *self, void* closure);
PyObject* Brownian_get_states (m00nny::Brownian *self, void* closure);

static PyMethodDef Brownian_methods[] =
{
    {"at",  (PyCFunction)Brownian_at,  METH_VARARGS | METH_KEYWORDS, "The states at these times, given what is known of the path."},
    {"pin", (PyCFunction)Brownian_pin, METH_VARARGS | METH_KEYWORDS, "From here on the state at this time is this one."},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef Brownian_getsetters[] =
{
    {"times",  (getter)Brownian_get_times,  NULL, "The known times, ascending: [*paths, known].", NULL},
    {"states", (getter)Brownian_get_states, NULL, "The states at the known times: [*paths, known, *shape].", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject BrownianType =
{
    .ob_base      = PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name      = "Brownian",
    .tp_basicsize = sizeof(m00nny::Brownian),
    .tp_dealloc   = (destructor)Brownian_dealloc,
    .tp_repr      = (reprfunc)Brownian_repr,
    .tp_call      = (ternaryfunc)Brownian_at,
    .tp_flags     = Py_TPFLAGS_DEFAULT,
    .tp_doc       = "A Brownian path, known where it has been looked at.",
    .tp_methods   = Brownian_methods,
    .tp_getset    = Brownian_getsetters,
    .tp_init      = (initproc)Brownian_init,
    .tp_new       = (newfunc)Brownian_new,
};
#endif // LIBM00NNY_BROWNIAN_H
