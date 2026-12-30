#include "algorithm/brownian.h"

#include <torch/csrc/Generator.h>

#include <sstream>
#include <stdexcept>
#include <tuple>

namespace m00nny {

namespace {
int64_t product(const std::vector<int64_t>& axes)
{
    int64_t n = 1;
    for (const int64_t a : axes) n *= a;
    return n;
}

std::string said(at::IntArrayRef axes) { std::ostringstream s; s << axes; return s.str(); }

// of [path, m, element], for each path the rows index[path, n]: [path, n, element]
torch::Tensor rows(const torch::Tensor& of, const torch::Tensor& index)
{
    const int64_t p = of.size(0), m = of.size(1), n = index.size(1), e = of.size(2);
    const torch::Tensor first = torch::arange(p, index.options()).unsqueeze(1) * m;
    return of.reshape({p * m, e}).index_select(0, (index + first).reshape(-1)).reshape({p, n, e});
}
} // namespace

BrownianPath::BrownianPath(const torch::Tensor& start, const torch::Tensor& time, const torch::Tensor& std,
                           std::optional<at::Generator> generator)
    : generator_(std::move(generator))
{
    if (!start.is_floating_point()) throw std::invalid_argument("start must be of a floating point dtype");
    const int64_t axes = time.dim();
    if (start.dim() < axes || start.sizes().slice(0, axes) != time.sizes())
        throw std::invalid_argument("the first axes of start " + said(start.sizes()) + " must be those of time " + said(time.sizes()));
    paths_.assign(start.sizes().begin(), start.sizes().begin() + axes);
    shape_.assign(start.sizes().begin() + axes, start.sizes().end());
    const int64_t p = product(paths_), e = product(shape_);
    times_ = clock(time, "time");
    states_ = start.reshape({p, 1, e});
    const torch::Tensor s = std.to(start.options());
    if (!(s >= 0).all().item<bool>()) throw std::invalid_argument("std must not be negative");
    std_ = s.dim() == 0 ? s : s.expand(start.sizes()).reshape({p, 1, e});
}

torch::Tensor
BrownianPath::clock(const torch::Tensor& times, const char* name) const
{
    torch::Tensor t = times.detach().to(torch::kFloat64);
    if (states_.defined()) t = t.to(states_.device());
    const int64_t axes = (int64_t)paths_.size();
    if (t.dim() == 0) t = t.expand(paths_);                                     // one number for every path
    const bool fits = t.dim() >= axes && t.dim() <= axes + 1 && t.sizes().slice(0, axes) == at::IntArrayRef(paths_);
    if (!fits)
        throw std::invalid_argument(std::string(name) + " must be a number, " + said(paths_) + " or that and an axis of its own, not " + said(times.sizes()));
    if (!t.isfinite().all().item<bool>()) throw std::invalid_argument(std::string(name) + " must be finite");
    return t.reshape({product(paths_), t.dim() == axes ? 1 : t.size(axes)});
}

std::vector<int64_t>
BrownianPath::outer(std::optional<int64_t> n) const
{
    std::vector<int64_t> axes = paths_;
    if (n) axes.push_back(*n);
    axes.insert(axes.end(), shape_.begin(), shape_.end());
    return axes;
}

torch::Tensor
BrownianPath::at(const torch::Tensor& times, bool remember)
{
    const torch::Tensor t = clock(times, "times");
    const bool several = times.dim() == (int64_t)paths_.size() + 1;
    const int64_t p = times_.size(0), n = t.size(1), e = states_.size(2);
    if ((t < times_.slice(1, 0, 1)).any().item<bool>())
        throw std::invalid_argument("a time is before the first known one");

    // Of a path known at many times, only the known ones around those asked for matter: at most two for each.
    torch::Tensor near;                                                         // empty: all of them
    if (times_.size(1) > 2 * n)
    {
        const torch::Tensor at_or_before = torch::searchsorted(times_, t, /*out_int32=*/false, /*right=*/true) - 1;
        near = std::get<0>(torch::cat({at_or_before, (at_or_before + 1).clamp_max(times_.size(1) - 1)}, 1).sort(1));
    }
    const torch::Tensor around = near.defined() ? times_.gather(1, near) : times_;
    const int64_t known = around.size(1), all = known + n;

    // The known and the asked times in one row. The sort is stable and the known come first: at a known time, the known
    // state is the one to the left, at no distance.
    torch::Tensor sorted, order;
    std::tie(sorted, order) = torch::cat({around, t}, 1).sort(/*stable=*/true, /*dim=*/1, /*descending=*/false);
    const torch::Tensor is_known = order < known;
    const torch::Tensor place = torch::arange(all, order.options()).expand_as(order);
    const torch::Tensor before = std::get<0>(torch::where(is_known, place, torch::zeros_like(place)).cummax(1));
    const torch::Tensor after = std::get<0>(torch::where(is_known, place, torch::full_like(place, all)).flip(1).cummin(1)).flip(1);
    // Where each asked time went, and the known ones around it.
    const torch::Tensor here = order.argsort(/*stable=*/true, 1, false).slice(1, known);
    const torch::Tensor left = before.gather(1, here), next = after.gather(1, here), between = next < all;

    torch::Tensor drawn, walk = torch::randn({p, all, e}, generator_, states_.options().requires_grad(false));
    {
        torch::NoGradGuard no_grad;
        const torch::Tensor passed = torch::cat({torch::zeros({p, 1}, sorted.options()), sorted.diff(1, 1)}, 1);
        walk.mul_(passed.sqrt().to(walk.dtype()).unsqueeze(-1)).mul_(std_).cumsum_(1);
        drawn = rows(walk, here).sub_(rows(walk, left));
    }
    const auto state = [&](const torch::Tensor& at_place)
    {
        if (times_.size(1) == 1) return states_;
        const torch::Tensor which = order.gather(1, at_place);
        return rows(states_, near.defined() ? near.gather(1, which) : which);
    };
    const torch::Tensor from = state(left);
    if (between.any().item<bool>())
    {
        const torch::Tensor right = torch::where(between, next, left), t0 = sorted.gather(1, left);
        const torch::Tensor length = sorted.gather(1, right) - t0;
        const torch::Tensor share = torch::where(length > 0, (t - t0) / length, torch::zeros_like(length)).to(walk.dtype()).unsqueeze(-1);
        drawn = drawn - share * (rows(walk, right) - rows(walk, left) - (state(right) - from));
    }
    drawn = drawn + from;

    if (remember && n > 0)
    {
        if (near.defined()) std::tie(sorted, order) = torch::cat({times_, t}, 1).sort(/*stable=*/true, 1, false);
        states_ = torch::cat({states_, drawn}, 1);
        if ((order.diff(1, 1) < 0).any().item<bool>()) states_ = rows(states_, order);
        times_ = sorted;
    }
    return drawn.reshape(outer(several ? std::optional<int64_t>(n) : std::nullopt));
}

void
BrownianPath::pin(const torch::Tensor& time, const torch::Tensor& state)
{
    const torch::Tensor t = clock(time, "time");
    if (t.size(1) != 1) throw std::invalid_argument("time must be one for each path");
    if (state.sizes() != at::IntArrayRef(outer(std::nullopt)))
        throw std::invalid_argument("state must be " + said(outer(std::nullopt)) + ", not " + said(state.sizes()));
    if ((times_ == t).any().item<bool>()) throw std::invalid_argument("the state at this time is known already");
    torch::Tensor sorted, order;
    std::tie(sorted, order) = torch::cat({times_, t}, 1).sort(1);
    states_ = rows(torch::cat({states_, state.to(states_.options()).reshape({t.size(0), 1, states_.size(2)})}, 1), order);
    times_ = sorted;
}

torch::Tensor
BrownianPath::known_times() const
{
    std::vector<int64_t> axes = paths_;
    axes.push_back(times_.size(1));
    return times_.reshape(axes);
}

torch::Tensor
BrownianPath::known_states() const { return states_.reshape(outer(times_.size(1))); }

} // namespace m00nny

/*
Python C API Functions
*/

// A number or a tensor. Omitted or None: the number dflt.
static bool
number_or_tensor(PyObject* o, const char* name, double dflt, torch::Tensor& out)
{
    if (m00nny::pyarg::given(o) && THPVariable_Check(o)) { out = THPVariable_Unpack(o); return true; }
    double value;
    if (!m00nny::pyarg::to_double(o, name, dflt, value)) return false;
    out = torch::scalar_tensor(value, torch::kFloat64);
    return true;
}

static bool
ready(m00nny::Brownian *self)
{
    if (self->path) return true;
    PyErr_SetString(PyExc_RuntimeError, "Brownian.__init__ was not called");
    return false;
}

PyObject*
Brownian_new
(PyTypeObject *type, PyObject *args, PyObject *kwds)
{
    return PyType_GenericNew(type, args, kwds);     // of zeros, which is an empty unique_ptr
}

int
Brownian_init
(m00nny::Brownian *self, PyObject *args, PyObject *kwds)
{
    const char* kwlist[] = {"start", "time", "std", "generator", NULL};
    PyObject *start = nullptr, *time = nullptr, *std_ = nullptr, *generator = nullptr;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|O$OO", (char**)kwlist, &start, &time, &std_, &generator)) return -1;
    torch::Tensor x, t, s;
    std::optional<at::Generator> g;
    if (!m00nny::pyarg::to_tensor(start, "start", x)
     || !number_or_tensor(time, "time", 0.0, t)
     || !number_or_tensor(std_, "std",  1.0, s)) return -1;
    LIBM00NNY_PY_TRY
    {
        if (m00nny::pyarg::given(generator))
        {
            if (!THPGenerator_Check(generator)) { PyErr_SetString(PyExc_TypeError, "generator must be a torch.Generator"); return -1; }
            g = THPGenerator_Unwrap(generator);
        }
        LibM00nnyNoGILScope no_gil;
        self->path = std::make_unique<m00nny::BrownianPath>(x, t, s, std::move(g));
        return 0;
    }
    LIBM00NNY_PY_CATCH(-1)
}

void
Brownian_dealloc
(m00nny::Brownian *self)
{
    self->path.reset();                             // Python never runs a C++ destructor
    Py_TYPE(self)->tp_free((PyObject*)self);
}

PyObject*
Brownian_repr
(m00nny::Brownian *self)
{
    if (!ready(self)) return NULL;
    LIBM00NNY_PY_TRY
    {
        std::ostringstream s;
        s << "<Brownian: known states " << self->path->known_states().sizes() << ">";
        return PyUnicode_FromString(s.str().c_str());
    }
    LIBM00NNY_PY_CATCH(NULL)
}

PyObject*
Brownian_at
(m00nny::Brownian *self, PyObject *args, PyObject *kwds)
{
    const char* kwlist[] = {"times", "remember", NULL};
    PyObject *times = nullptr;
    int remember = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|p", (char**)kwlist, &times, &remember)) return NULL;
    torch::Tensor t, drawn;
    if (!ready(self) || !number_or_tensor(times, "times", 0.0, t)) return NULL;
    LIBM00NNY_PY_TRY
    {
        { LibM00nnyNoGILScope no_gil; drawn = self->path->at(t, remember != 0); }
        return THPVariable_Wrap(drawn);
    }
    LIBM00NNY_PY_CATCH(NULL)
}

PyObject*
Brownian_pin
(m00nny::Brownian *self, PyObject *args, PyObject *kwds)
{
    const char* kwlist[] = {"time", "state", NULL};
    PyObject *time = nullptr, *state = nullptr;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO", (char**)kwlist, &time, &state)) return NULL;
    torch::Tensor t, x;
    if (!ready(self) || !number_or_tensor(time, "time", 0.0, t) || !m00nny::pyarg::to_tensor(state, "state", x)) return NULL;
    LIBM00NNY_PY_TRY
    {
        { LibM00nnyNoGILScope no_gil; self->path->pin(t, x); }
        Py_RETURN_NONE;
    }
    LIBM00NNY_PY_CATCH(NULL)
}

PyObject*
Brownian_get_times
(m00nny::Brownian *self, void*)
{
    if (!ready(self)) return NULL;
    LIBM00NNY_PY_TRY { return THPVariable_Wrap(self->path->known_times()); }
    LIBM00NNY_PY_CATCH(NULL)
}

PyObject*
Brownian_get_states
(m00nny::Brownian *self, void*)
{
    if (!ready(self)) return NULL;
    LIBM00NNY_PY_TRY { return THPVariable_Wrap(self->path->known_states()); }
    LIBM00NNY_PY_CATCH(NULL)
}
