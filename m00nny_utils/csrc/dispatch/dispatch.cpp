#include "dispatch.h"

#include <ATen/ops/scaled_dot_product_attention_native.h>
#include <torch/library.h>

#include <memory>
#include <mutex>

namespace {
    thread_local int64_t active = 0;          // rules active on this thread
    PyObject* handler = nullptr;              // a strong reference, set under the GIL
    std::unique_ptr<torch::Library> library;  // the registrations, while installed
    std::mutex library_mutex;

    struct GIL
    {
        PyGILState_STATE state;
        GIL() : state(PyGILState_Ensure()) {}
        ~GIL() { PyGILState_Release(state); }
    };

    PyObject* tensor_or_none(const std::optional<at::Tensor>& t)
    {
        if (t.has_value() && t->defined()) return THPVariable_Wrap(*t);
        Py_RETURN_NONE;
    }

    at::Tensor
    sdpa(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
         const std::optional<at::Tensor>& attn_mask, double dropout_p, bool is_causal,
         std::optional<double> scale, bool enable_gqa)
    {
        if (active == 0 || handler == nullptr)
            return at::native::scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal,
                                                            scale, enable_gqa);
        GIL gil;
        PyObject* s = scale.has_value() ? PyFloat_FromDouble(*scale) : (Py_INCREF(Py_None), Py_None);
        PyObject* args = Py_BuildValue("(NNNNdOOO)", THPVariable_Wrap(query), THPVariable_Wrap(key),
                                       THPVariable_Wrap(value), tensor_or_none(attn_mask), dropout_p,
                                       is_causal ? Py_True : Py_False, s, enable_gqa ? Py_True : Py_False);
        Py_DECREF(s);
        if (args == nullptr) throw std::runtime_error("dispatch: the call's arguments could not be built");
        PyObject* out = PyObject_CallObject(handler, args);
        Py_DECREF(args);
        if (out == nullptr)
        {
            PyObject *type, *val, *tb;
            PyErr_Fetch(&type, &val, &tb);
            PyObject* text = val ? PyObject_Str(val) : nullptr;
            std::string message = text ? PyUnicode_AsUTF8(text) : "the rule raised";
            Py_XDECREF(text); Py_XDECREF(type); Py_XDECREF(val); Py_XDECREF(tb);
            throw std::runtime_error("scaled_dot_product_attention rule: " + message);
        }
        if (!THPVariable_Check(out))
        {
            Py_DECREF(out);
            throw std::runtime_error("scaled_dot_product_attention rule: did not give a tensor");
        }
        at::Tensor result = THPVariable_Unpack(out);
        Py_DECREF(out);
        return result;
    }

    void install()
    {
        std::lock_guard<std::mutex> lock(library_mutex);
        if (library) return;
        library = std::make_unique<torch::Library>(torch::Library::IMPL, "aten", std::nullopt, __FILE__, __LINE__);
        // the Autograd key of each backend, then the backend keys through CompositeExplicitAutograd
        for (uint8_t b = static_cast<uint8_t>(c10::BackendComponent::CPUBit);
             b <= static_cast<uint8_t>(c10::BackendComponent::EndOfBackendKeys); ++b)
        {
            auto key = c10::getAutogradKeyFromBackend(static_cast<c10::BackendComponent>(b));
            if (key == c10::DispatchKey::AutogradOther) continue;
            library->impl("scaled_dot_product_attention", torch::dispatch(key, TORCH_FN(sdpa)));
        }
        library->impl("scaled_dot_product_attention",
                      torch::dispatch(c10::DispatchKey::CompositeExplicitAutograd, TORCH_FN(sdpa)));
    }
}

PyObject* dispatch_install(PyObject* self, PyObject* args)
{
    LIBM00NNY_PY_TRY { install(); Py_RETURN_NONE; }
    LIBM00NNY_PY_CATCH(NULL)
}

PyObject* dispatch_uninstall(PyObject* self, PyObject* args)
{
    LIBM00NNY_PY_TRY
    {
        std::lock_guard<std::mutex> lock(library_mutex);
        library.reset();
        Py_RETURN_NONE;
    }
    LIBM00NNY_PY_CATCH(NULL)
}

PyObject* dispatch_installed(PyObject* self, PyObject* args)
{
    return PyBool_FromLong(library != nullptr);
}

PyObject* dispatch_set_handler(PyObject* self, PyObject* args, PyObject* kwds)
{
    const char* keywords[] = {"handler", NULL};
    PyObject* h = nullptr;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O", (char**)keywords, &h)) return NULL;
    if (h != Py_None && !PyCallable_Check(h)) { PyErr_SetString(PyExc_TypeError, "handler: a callable or None"); return NULL; }
    Py_XDECREF(handler);
    handler = h == Py_None ? nullptr : (Py_INCREF(h), h);
    Py_RETURN_NONE;
}

PyObject* dispatch_enter(PyObject* self, PyObject* args) { ++active; Py_RETURN_NONE; }

PyObject* dispatch_exit(PyObject* self, PyObject* args)
{
    if (active > 0) --active;
    Py_RETURN_NONE;
}

PyObject* dispatch_sdpa(PyObject* self, PyObject* args, PyObject* kwds)
{
    const char* keywords[] = {"query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa", NULL};
    PyObject *pq = nullptr, *pk = nullptr, *pv = nullptr, *pm = nullptr, *pscale = nullptr;
    double dropout_p = 0.0;
    int is_causal = 0, enable_gqa = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOO|OdpOp", (char**)keywords, &pq, &pk, &pv, &pm, &dropout_p,
                                     &is_causal, &pscale, &enable_gqa)) return NULL;
    torch::Tensor q, k, v;
    if (!m00nny::pyarg::to_tensor(pq, "query", q) || !m00nny::pyarg::to_tensor(pk, "key", k)
        || !m00nny::pyarg::to_tensor(pv, "value", v)) return NULL;
    std::optional<at::Tensor> mask;
    if (m00nny::pyarg::given(pm))
    {
        torch::Tensor m;
        if (!m00nny::pyarg::to_tensor(pm, "attn_mask", m)) return NULL;
        mask = m;
    }
    std::optional<double> scale;
    if (m00nny::pyarg::given(pscale))
    {
        double s;
        if (!m00nny::pyarg::to_double(pscale, "scale", 0.0, s)) return NULL;
        scale = s;
    }
    LIBM00NNY_PY_TRY
    {
        // the composite itself (with the GIL held: a rule calls it from Python, and it is short of what it calls)
        return THPVariable_Wrap(at::native::scaled_dot_product_attention(q, k, v, mask, dropout_p, is_causal != 0,
                                                                         scale, enable_gqa != 0));
    }
    LIBM00NNY_PY_CATCH(NULL)
}

PyMODINIT_FUNC
PyInit_dispatch
(void)
{
    return LibM00nnyCreateModule(&Dispatch_Module);
}
