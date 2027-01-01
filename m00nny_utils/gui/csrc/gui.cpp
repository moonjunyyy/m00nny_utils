#include "gui.h"

#include <cstring>
#include <stdexcept>

using namespace m00nny::gui;

namespace {

/* A reference held for a scope, by a thread that may use Python. */
struct Ref
{
    PyObject* object;
    explicit Ref(PyObject* owned = nullptr) : object(owned) {}
    ~Ref() { Py_XDECREF(object); }
    Ref(const Ref&) = delete;
    Ref& operator=(const Ref&) = delete;
    explicit operator bool() const { return object != nullptr; }
    operator PyObject*() const { return object; }
};

/* Thrown when a Python exception is already set. */
struct PythonError {};

PyObject* checked(PyObject* owned)
{
    if (!owned) throw PythonError();
    return owned;
}

// Runs `act`; a C++ exception becomes a Python one. The return of a failure is `failed`.
template <typename F, typename R>
R guarded(R failed, F&& act)
{
    try { return act(); }
    catch (const PythonError&) {}
    catch (const std::bad_alloc&) { PyErr_NoMemory(); }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); }
    return failed;
}

std::string text_of(PyObject* object)
{
    const char* text = PyUnicode_AsUTF8(object);
    if (!text) throw PythonError();
    return text;
}

std::optional<double> number_of(PyObject* object)
{
    if (object == Py_None) return std::nullopt;
    const double value = PyFloat_AsDouble(object);
    if (value == -1.0 && PyErr_Occurred()) throw PythonError();
    return value;
}

/* An array of numbers seen through the buffer protocol, with its rows one after another. */
struct Array
{
    Py_buffer view{};
    int parts = 1;          // 2: complex
    bool wide = true;       // of doubles, else of floats

    Array(PyObject* object, int dimensions)
    {
        if (PyObject_GetBuffer(object, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0) throw PythonError();
        const char* format = view.format ? view.format : "B";
        if (std::strchr("@=", *format)) format++;
        if (*format == 'Z') { parts = 2; format++; }
        wide = *format == 'd';
        if ((*format != 'd' && *format != 'f') || view.ndim != dimensions)
        {
            PyBuffer_Release(&view);
            throw std::invalid_argument("an array of float or complex numbers with " + std::to_string(dimensions) + " dimension(s) is needed");
        }
    }
    ~Array() { PyBuffer_Release(&view); }
    Array(const Array&) = delete;
};

std::shared_ptr<const FieldImage> image_of(PyObject* values)
{
    const Array array(values, 2);
    const int height = static_cast<int>(array.view.shape[0]), width = static_cast<int>(array.view.shape[1]);
    if (width == 0 || height == 0) throw std::invalid_argument("the field is empty");
    const LibM00nnyNoGILScope without;
    return array.wide ? FieldImage::from(static_cast<const double*>(array.view.buf), width, height, array.parts)
                      : FieldImage::from(static_cast<const float*>(array.view.buf), width, height, array.parts);
}

std::vector<double> numbers_of(PyObject* values)
{
    const Array array(values, 1);
    if (!array.wide || array.parts != 1) throw std::invalid_argument("a curve is of 64-bit real numbers");
    const auto* first = static_cast<const double*>(array.view.buf);
    return {first, first + array.view.shape[0]};
}

std::vector<Curve> curves_of(PyObject* list)
{
    const Ref items(checked(PySequence_Tuple(list)));
    std::vector<Curve> curves;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(items.object); i++)
    {
        PyObject *x, *y;
        const char* name;
        const Ref item(checked(PySequence_Tuple(PyTuple_GET_ITEM(items.object, i))));
        if (!PyArg_ParseTuple(item, "OOs", &x, &y, &name)) throw PythonError();
        curves.push_back({numbers_of(x), numbers_of(y), name});
        if (curves.back().x.size() != curves.back().y.size()) throw std::invalid_argument(std::string(name) + ": x and y differ in length");
    }
    return curves;
}

Value value_of(PyObject* object, Control::Kind kind)
{
    switch (kind)
    {
    case Control::SWITCH:
    case Control::BUTTON: return PyObject_IsTrue(object) == 1;
    case Control::CHOICE:
    case Control::INTEGER:
    {
        const long value = PyLong_AsLong(object);
        if (value == -1 && PyErr_Occurred()) throw PythonError();
        return value;
    }
    case Control::REAL: return number_of(object).value_or(0.0);
    default: return text_of(object);
    }
}

PyObject* object_of(const Value& value)
{
    if (const bool* b = std::get_if<bool>(&value)) return PyBool_FromLong(*b);
    if (const long* l = std::get_if<long>(&value)) return PyLong_FromLong(*l);
    if (const double* d = std::get_if<double>(&value)) return PyFloat_FromDouble(*d);
    return PyUnicode_FromString(std::get<std::string>(value).c_str());
}

// (name, label, help, kind, value, low, high, step, choices, log, tiles, more, glyph, unit, group)
Control control_of(PyObject* object)
{
    const Ref item(checked(PySequence_Tuple(object)));
    const char *name, *label, *help, *kind, *unit = "", *group = "";
    PyObject *value, *low, *high, *step, *choices;
    int log, tiles, more, glyph;
    if (!PyArg_ParseTuple(item, "ssssOOOOOpppp|ss", &name, &label, &help, &kind, &value, &low, &high, &step, &choices,
                          &log, &tiles, &more, &glyph, &unit, &group)) throw PythonError();
    static const struct { const char* name; Control::Kind kind; } kinds[] = {{"switch", Control::SWITCH}, {"choice", Control::CHOICE},
        {"integer", Control::INTEGER}, {"real", Control::REAL}, {"text", Control::TEXT}, {"lines", Control::LINES}, {"button", Control::BUTTON}};
    Control control;
    control.log = log != 0, control.tiles = tiles != 0, control.more = more != 0, control.glyph = glyph != 0;
    control.name = name, control.label = label, control.help = help, control.unit = unit, control.group = group;
    bool known = false;
    for (const auto& one : kinds)
        if (std::strcmp(one.name, kind) == 0) { control.kind = one.kind; known = true; }
    if (!known) throw std::invalid_argument(std::string("no kind of control is called ") + kind);
    control.value = value_of(value, control.kind);
    control.low = number_of(low), control.high = number_of(high), control.step = number_of(step).value_or(0.0);
    const Ref names(checked(PySequence_Tuple(choices)));
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(names.object); i++) control.choices.push_back(text_of(PyTuple_GET_ITEM(names.object, i)));
    return control;
}

/*
What a call into Python from the window or a worker left behind: said in the status line. An error of the values given
(ValueError, OSError) is told by its message alone; anything else is a fault of the program and is printed whole too.
*/
void tell_error(Window* window)
{
    if (!PyErr_Occurred()) return;
    const bool plain = PyErr_ExceptionMatches(PyExc_ValueError) || PyErr_ExceptionMatches(PyExc_OSError);
    const Ref error(PyErr_GetRaisedException());
    const Ref text(PyObject_Str(error));
    std::string line = text ? PyUnicode_AsUTF8(text) : "";
    PyErr_Clear();
    if (plain) return window->status(line);
    line = std::string(Py_TYPE(error.object)->tp_name) + ": " + line;
    if (line == window->trouble()) return;      // a fault at each move of the pointer is one fault
    window->fault(line);
    PyErr_DisplayException(error);
}

/* A Python callable that any thread may own, call and let go of. */
std::shared_ptr<PyObject> shared(PyObject* borrowed)
{
    return std::shared_ptr<PyObject>(Py_NewRef(borrowed), [](PyObject* object)
    {
        if (Py_IsFinalizing()) return;
        const LibM00nnyGILScope gil;
        Py_DECREF(object);
    });
}

std::vector<Stroke> strokes_of(PyObject* list)
{
    const Ref items(checked(PySequence_Tuple(list)));
    std::vector<Stroke> strokes;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(items.object); i++)
    {
        PyObject *points, *color;
        Stroke stroke;
        int fill;
        if (!PyArg_ParseTuple(PyTuple_GET_ITEM(items.object, i), "OfpO", &points, &stroke.width, &fill, &color)) throw PythonError();
        const Array array(points, 2);
        if (array.wide || array.parts != 1 || array.view.shape[1] != 2) throw std::invalid_argument("the points of a stroke are rows of 2 32-bit numbers");
        const auto* first = static_cast<const float*>(array.view.buf);
        stroke.points.assign(first, first + 2 * array.view.shape[0]);
        stroke.fill = fill != 0;
        Color rgb;
        if (color != Py_None)
        {
            if (!PyArg_ParseTuple(color, "fff", &rgb[0], &rgb[1], &rgb[2])) throw PythonError();
            stroke.color = rgb;
        }
        strokes.push_back(std::move(stroke));
    }
    return strokes;
}

// Of a sequence, each of its items with `take`.
template <typename T, typename F>
std::vector<T> each_of(PyObject* list, F&& take)
{
    const Ref items(checked(PySequence_Tuple(list)));
    std::vector<T> all;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(items.object); i++) all.push_back(take(PyTuple_GET_ITEM(items.object, i)));
    return all;
}

std::vector<std::pair<std::string, std::string>> pairs_of(PyObject* list)
{
    return each_of<std::pair<std::string, std::string>>(list, [](PyObject* one)
    {
        const char *a, *b;
        if (!PyArg_ParseTuple(one, "ss", &a, &b)) throw PythonError();
        return std::pair<std::string, std::string>(a, b);
    });
}

std::vector<MenuItem> menu_of(PyObject* list)       // None: a line; (id, label, keys, state or -1); (label, [items])
{
    return each_of<MenuItem>(list, [](PyObject* one)
    {
        MenuItem item;
        if (one == Py_None) { item.line = true; return item; }
        const char *id, *label, *keys = "";
        if (PyTuple_Check(one) && PyTuple_GET_SIZE(one) == 2 && !PyUnicode_Check(PyTuple_GET_ITEM(one, 1)))
        {
            PyObject* under;
            if (!PyArg_ParseTuple(one, "sO", &label, &under)) throw PythonError();
            item.label = label, item.children = menu_of(under);
            return item;
        }
        if (!PyArg_ParseTuple(one, "ss|si", &id, &label, &keys, &item.state)) throw PythonError();
        item.id = id, item.label = label, item.keys = keys;
        return item;
    });
}

std::vector<Part> parts_of(PyObject* list)
{
    return each_of<Part>(list, [](PyObject* one)
    {
        const char *title, *path, *note;
        int on, here;
        if (!PyArg_ParseTuple(one, "ssspp", &title, &path, &note, &on, &here)) throw PythonError();
        return Part{title, path, note, on != 0, here != 0};
    });
}

std::vector<std::string> texts_of(PyObject* list)
{
    const Ref all(checked(PySequence_Tuple(list)));
    std::vector<std::string> made;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(all.object); i++)
    {
        const char* one = PyUnicode_AsUTF8(PyTuple_GET_ITEM(all.object, i));
        if (!one) throw PythonError();
        made.emplace_back(one);
    }
    return made;
}

} // namespace

// ── Window ───────────────────────────────────────────────────────────────

int
Window_init
(WindowObject *self, PyObject *args, PyObject *kwds)
{
    static const char* names[] = {"title", "controls", "width", "height", "x_label", "y_label", "on_change", "on_pick", "on_point", "on_file", "groups", "panel", "on_event", "desk", "panes", "outline", NULL};
    const char *title, *x_label = "", *y_label = "";
    PyObject *controls = NULL, *on_change = Py_None, *on_pick = Py_None, *on_point = Py_None, *on_file = Py_None, *groups = NULL, *on_event = Py_None, *panes = NULL;
    int desk = 0, outline = 0;
    WindowOptions options;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "s|OiissOOOOOiOpOp", const_cast<char**>(names), &title, &controls,
                                     &options.width, &options.height, &x_label, &y_label, &on_change, &on_pick, &on_point, &on_file, &groups, &options.panel, &on_event, &desk, &panes, &outline)) return -1;
    if (self->window) { PyErr_SetString(PyExc_RuntimeError, "the window is made already"); return -1; }
    return guarded(-1, [&]
    {
        options.title = title, options.x_label = x_label, options.y_label = y_label;
        if (controls)
        {
            const Ref list(checked(PySequence_Tuple(controls)));
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(list.object); i++) options.controls.push_back(control_of(PyTuple_GET_ITEM(list.object, i)));
        }
        if (groups)
        {
            const Ref list(checked(PySequence_Tuple(groups)));
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(list.object); i++)
            {
                const char *name, *head, *text;
                if (!PyArg_ParseTuple(PyTuple_GET_ITEM(list.object, i), "sss", &name, &head, &text)) throw PythonError();
                options.groups.push_back({name, head, text});
            }
        }
        options.desk = desk != 0, options.outline = outline != 0;
        if (panes) options.panes = pairs_of(panes);
        auto window = std::make_unique<Window>(std::move(options));
        self->on_change = on_change == Py_None ? NULL : Py_NewRef(on_change);
        self->on_pick = on_pick == Py_None ? NULL : Py_NewRef(on_pick);
        // `self` outlives the callbacks: they are only called inside `run`, which its caller holds it for
        if (self->on_change) window->on_change = [self](const Changes& changes)
        {
            const LibM00nnyGILScope gil;
            const Ref all(PyDict_New());
            for (const auto& [name, value] : changes)
            {
                const Ref object(object_of(value));
                if (all && object) PyDict_SetItemString(all, name.c_str(), object);
            }
            if (!PyErr_Occurred()) const Ref answer(PyObject_CallOneArg(self->on_change, all));
            tell_error(self->window);
        };
        if (self->on_pick) window->on_pick = [self](double x)
        {
            const LibM00nnyGILScope gil;
            const Ref answer(PyObject_CallFunction(self->on_pick, "d", x));
            tell_error(self->window);
        };
        self->on_point = on_point == Py_None ? NULL : Py_NewRef(on_point);
        self->on_file = on_file == Py_None ? NULL : Py_NewRef(on_file);
        if (self->on_point) window->on_point = [self](const std::string& stage, double x, double y)
        {
            const LibM00nnyGILScope gil;
            const Ref answer(PyObject_CallFunction(self->on_point, "sdd", stage.c_str(), x, y));
            tell_error(self->window);
        };
        if (self->on_file) window->on_file = [self](const std::string& path)
        {
            const LibM00nnyGILScope gil;
            const Ref answer(PyObject_CallFunction(self->on_file, "s", path.c_str()));
            tell_error(self->window);
        };
        self->on_event = on_event == Py_None ? NULL : Py_NewRef(on_event);
        if (self->on_event) window->on_event = [self](const std::string& kind, const std::string& name, long number)
        {
            const LibM00nnyGILScope gil;
            const Ref answer(PyObject_CallFunction(self->on_event, "ssl", kind.c_str(), name.c_str(), number));
            const bool taken = answer && PyObject_IsTrue(answer.object) == 1;
            tell_error(self->window);
            return taken;
        };
        window->on_beat = []            // Ctrl-C, which Python only notes until someone asks
        {
            const LibM00nnyGILScope gil;
            return PyErr_CheckSignals() == 0;
        };
        self->window = window.release();
        return 0;
    });
}

int
Window_traverse
(WindowObject *self, visitproc visit, void *arg)
{
    Py_VISIT(self->on_change);
    Py_VISIT(self->on_pick);
    Py_VISIT(self->on_point);
    Py_VISIT(self->on_file);
    Py_VISIT(self->on_event);
    return 0;
}

int
Window_clear
(WindowObject *self)
{
    Py_CLEAR(self->on_change);
    Py_CLEAR(self->on_pick);
    Py_CLEAR(self->on_point);
    Py_CLEAR(self->on_file);
    Py_CLEAR(self->on_event);
    return 0;
}

void
Window_dealloc
(WindowObject *self)
{
    PyObject_GC_UnTrack(self);
    if (Window* window = std::exchange(self->window, nullptr))
    {
        const LibM00nnyNoGILScope without;      // its workers may be waiting for Python
        delete window;
    }
    Window_clear(self);
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

namespace {

// The body of a method: `act` gets the window; None is returned.
template <typename F>
PyObject* with(WindowObject* self, F&& act)
{
    if (!self->window) { PyErr_SetString(PyExc_RuntimeError, "the window was not made"); return NULL; }
    return guarded(static_cast<PyObject*>(NULL), [&]() -> PyObject*
    {
        act(*self->window);
        return Py_NewRef(Py_None);
    });
}

} // namespace

PyObject*
Window_run
(WindowObject *self, PyObject *)
{
    PyObject* done = with(self, [](Window& window)
    {
        const LibM00nnyNoGILScope without;
        window.run();
    });
    if (done && PyErr_Occurred()) Py_CLEAR(done);     // a signal's exception, which ended it
    return done;
}

PyObject* Window_quit(WindowObject *self, PyObject *) { return with(self, [](Window& w) { w.quit(); }); }
PyObject* Window_field(WindowObject *self, PyObject *values) { return with(self, [&](Window& w) { w.field(image_of(values)); }); }
PyObject* Window_curves(WindowObject *self, PyObject *list) { return with(self, [&](Window& w) { w.curves(curves_of(list)); }); }
PyObject* Window_marker(WindowObject *self, PyObject *x) { return with(self, [&](Window& w) { w.marker(number_of(x)); }); }
PyObject* Window_status(WindowObject *self, PyObject *text) { return with(self, [&](Window& w) { w.status(text_of(text)); }); }
PyObject* Window_save(WindowObject *self, PyObject *path) { return with(self, [&](Window& w) { w.save(text_of(path)); }); }
PyObject* Window_turning(WindowObject *self, PyObject *seconds) { return with(self, [&](Window& w) { w.turning(number_of(seconds).value_or(0.0)); }); }
PyObject* Window_magnitude(WindowObject *self, PyObject *on) { return with(self, [&](Window& w) { w.magnitude(PyObject_IsTrue(on) == 1); }); }

PyObject* Window_scale(WindowObject *self, PyObject *value) { return with(self, [&](Window& w) { w.scale(number_of(value).value_or(0.0)); }); }
PyObject* Window_ask_file(WindowObject *self, PyObject *title) { return with(self, [&](Window& w) { w.ask_file(text_of(title)); }); }

PyObject*
Window_legend
(WindowObject *self, PyObject *args)
{
    const char *title, *low = "", *middle = "", *high = "", *unit = "";
    if (!PyArg_ParseTuple(args, "s|ssss", &title, &low, &middle, &high, &unit)) return NULL;
    return with(self, [&](Window& w) { w.legend({title, low, middle, high, unit}); });
}

PyObject*
Window_labels
(WindowObject *self, PyObject *list)
{
    return with(self, [&](Window& w)
    {
        const Ref items(checked(PySequence_Tuple(list)));
        std::vector<Label> all;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(items.object); i++)
        {
            Label one;
            const char* text;
            const Ref item(checked(PySequence_Tuple(PyTuple_GET_ITEM(items.object, i))));
            if (!PyArg_ParseTuple(item, "dds", &one.x, &one.y, &text)) throw PythonError();
            one.text = text;
            all.push_back(std::move(one));
        }
        w.labels(std::move(all));
    });
}

PyObject*
Window_mark
(WindowObject *self, PyObject *args)
{
    const char* name;
    long first, last;
    if (!PyArg_ParseTuple(args, "sll", &name, &first, &last)) return NULL;
    return with(self, [&](Window& w) { w.mark(name, first, last); });
}

PyObject*
Window_text
(WindowObject *self, PyObject *name)
{
    std::string held;
    const char* of = PyUnicode_AsUTF8(name);
    if (!of) return NULL;
    const Ref done(with(self, [&](Window& w) { held = w.text(of); }));
    return done ? PyUnicode_FromStringAndSize(held.data(), static_cast<Py_ssize_t>(held.size())) : NULL;
}

PyObject*
Window_held
(WindowObject *self, PyObject *)
{
    std::string held;
    const Ref done(with(self, [&](Window& w) { held = w.held(); }));
    return done ? PyUnicode_FromStringAndSize(held.data(), static_cast<Py_ssize_t>(held.size())) : NULL;
}

PyObject*
Window_glyph
(WindowObject *self, PyObject *args)
{
    const char* name;
    int choice;
    PyObject* list;
    if (!PyArg_ParseTuple(args, "siO", &name, &choice, &list)) return NULL;
    return with(self, [&](Window& w)
    {
        w.glyph(name, choice, strokes_of(list));
    });
}

PyObject*
Window_span
(WindowObject *self, PyObject *args)
{
    Span span;
    int ruler = 0;
    const char* unit = "";
    if (!PyArg_ParseTuple(args, "dddd|psd", &span.x0, &span.x1, &span.y0, &span.y1, &ruler, &unit, &span.per)) return NULL;
    span.ruler = ruler != 0, span.unit = unit;
    return with(self, [&](Window& w)
    {
        if (!(span.x1 > span.x0) || !(span.y1 > span.y0)) throw std::invalid_argument("a span goes from low to high");
        w.span(span);
    });
}

PyObject*
Window_segments
(WindowObject *self, PyObject *values)
{
    return with(self, [&](Window& w)
    {
        const Array array(values, 2);
        if (array.wide || array.parts != 1 || array.view.shape[1] != 5) throw std::invalid_argument("segments are rows of 5 32-bit numbers");
        std::vector<Segment> all(static_cast<std::size_t>(array.view.shape[0]));
        if (!all.empty()) std::memcpy(all.data(), array.view.buf, all.size() * sizeof(Segment));
        w.segments(std::move(all));
    });
}

PyObject*
Window_show_only
(WindowObject *self, PyObject *names)
{
    return with(self, [&](Window& window)
    {
        const Ref list(checked(PySequence_Tuple(names)));
        std::vector<std::string> all;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(list.object); i++) all.push_back(text_of(PyTuple_GET_ITEM(list.object, i)));
        window.show_only(std::move(all));
    });
}

PyObject*
Window_summary
(WindowObject *self, PyObject *args)
{
    const char *group, *text;
    if (!PyArg_ParseTuple(args, "ss", &group, &text)) return NULL;
    return with(self, [&](Window& w) { w.summary(group, text); });
}

PyObject*
Window_axes
(WindowObject *self, PyObject *args)
{
    const char *x, *y;
    if (!PyArg_ParseTuple(args, "ss", &x, &y)) return NULL;
    return with(self, [&](Window& w) { w.axes(x, y); });
}

PyObject* Window_step(WindowObject *self, PyObject *name) { return with(self, [&](Window& w) { w.step(text_of(name)); }); }

PyObject*
Window_set
(WindowObject *self, PyObject *args, PyObject *kwds)
{
    static const char* names[] = {"name", "kind", "value", "tell", NULL};
    const char *name, *kind;
    PyObject *value;
    int tell = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "ssO|p", const_cast<char**>(names), &name, &kind, &value, &tell)) return NULL;
    return with(self, [&](Window& window)
    {
        const Control::Kind which = std::strcmp(kind, "switch") == 0 ? Control::SWITCH : std::strcmp(kind, "choice") == 0 ? Control::CHOICE
            : std::strcmp(kind, "integer") == 0 ? Control::INTEGER : std::strcmp(kind, "real") == 0 ? Control::REAL
            : std::strcmp(kind, "lines") == 0 ? Control::LINES : std::strcmp(kind, "button") == 0 ? Control::BUTTON : Control::TEXT;
        window.set(name, value_of(value, which), tell != 0);
    });
}

PyObject*
Window_submit
(WindowObject *self, PyObject *args)
{
    const char *worker;
    PyObject *work;
    if (!PyArg_ParseTuple(args, "sO", &worker, &work)) return NULL;
    return with(self, [&](Window& window)
    {
        window.submit(worker, [callable = shared(work), &window]
        {
            if (Py_IsFinalizing()) return;
            const LibM00nnyGILScope gil;
            const Ref answer(PyObject_CallNoArgs(callable.get()));
            tell_error(&window);
        });
    });
}

PyObject* Window_cancelled(PyObject *, PyObject *) { return PyBool_FromLong(Window::cancelled()); }

PyObject*
Window_menus
(WindowObject *self, PyObject *args)
{
    PyObject* a0;
    if (!PyArg_ParseTuple(args, "O", &a0)) return NULL;
    return with(self, [&](Window& w) { w.menus(menu_of(a0)); });
}

PyObject*
Window_tick
(WindowObject *self, PyObject *args)
{
    const char* a0;
    int a1;
    if (!PyArg_ParseTuple(args, "sp", &a0, &a1)) return NULL;
    return with(self, [&](Window& w) { w.tick(a0, a1 != 0); });
}

PyObject*
Window_tools
(WindowObject *self, PyObject *args)
{
    PyObject* a0;
    if (!PyArg_ParseTuple(args, "O", &a0)) return NULL;
    return with(self, [&](Window& w) { w.tools(each_of<ToolButton>(a0, [](PyObject* one)
    {
        ToolButton button;
        if (one == Py_None) return button;
        const char *id, *label, *help;
        PyObject* strokes;
        if (!PyArg_ParseTuple(one, "sssO", &id, &label, &help, &strokes)) throw PythonError();
        button.id = id, button.label = label, button.help = help, button.strokes = strokes_of(strokes);
        return button;
    })); });
}

PyObject*
Window_actions
(WindowObject *self, PyObject *args)
{
    PyObject* a0;
    if (!PyArg_ParseTuple(args, "O", &a0)) return NULL;
    return with(self, [&](Window& w) { w.actions(each_of<ActionButton>(a0, [](PyObject* one)
    {
        const char *id, *label;
        int on;
        if (!PyArg_ParseTuple(one, "ssp", &id, &label, &on)) throw PythonError();
        return ActionButton{id, label, on != 0};
    })); });
}

PyObject*
Window_arrange
(WindowObject *self, PyObject *args)
{
    const char* a0;
    if (!PyArg_ParseTuple(args, "s", &a0)) return NULL;
    return with(self, [&](Window& w) { w.arrange(a0); });
}

static std::vector<float> palette_of(PyObject* colors)
{
    const std::vector<double> all = colors && colors != Py_None ? numbers_of(colors) : std::vector<double>();
    if (!all.empty() && all.size() != 3 * FieldView::COLORS) throw std::invalid_argument("a palette is r, g, b of 9 colours");
    return {all.begin(), all.end()};
}

PyObject*
Window_palette
(WindowObject *self, PyObject *colors)
{
    return with(self, [&](Window& w) { w.palette(palette_of(colors)); });
}

PyObject*
Window_look
(WindowObject *self, PyObject *args)
{
    int a0;
    const char *a1, *a2;
    if (!PyArg_ParseTuple(args, "pss", &a0, &a1, &a2)) return NULL;
    return with(self, [&](Window& w) { w.look(a0 != 0, a1, a2); });
}

PyObject*
Window_letters
(WindowObject *self, PyObject *args)
{
    int a0;
    double a1;
    if (!PyArg_ParseTuple(args, "pd", &a0, &a1)) return NULL;
    return with(self, [&](Window& w) { w.letters(a0 != 0, a1); });
}

PyObject*
Window_ask
(WindowObject *self, PyObject *args)
{
    const char* a0;
    const char* a1;
    const char* a2;
    if (!PyArg_ParseTuple(args, "sss", &a0, &a1, &a2)) return NULL;
    return with(self, [&](Window& w) { w.ask(a0, a1, a2); });
}

PyObject*
Window_question
(WindowObject *self, PyObject *args)
{
    const char* a0;
    const char* a1;
    const char* a2;
    PyObject* a3;
    if (!PyArg_ParseTuple(args, "sssO", &a0, &a1, &a2, &a3)) return NULL;
    return with(self, [&](Window& w) { w.question(a0, a1, a2, each_of<std::string>(a3, text_of)); });
}

PyObject*
Window_open
(WindowObject *self, PyObject *args)
{
    const char* a0;
    const char* a1;
    const char* a2;
    if (!PyArg_ParseTuple(args, "sss", &a0, &a1, &a2)) return NULL;
    return with(self, [&](Window& w) { w.open(a0, a1, a2); });
}

PyObject*
Window_close
(WindowObject *self, PyObject *args)
{
    const char* a0;
    if (!PyArg_ParseTuple(args, "s", &a0)) return NULL;
    return with(self, [&](Window& w) { w.close(a0); });
}

PyObject*
Window_show
(WindowObject *self, PyObject *args)
{
    const char* a0;
    if (!PyArg_ParseTuple(args, "s", &a0)) return NULL;
    return with(self, [&](Window& w) { w.show(a0); });
}

PyObject*
Window_title
(WindowObject *self, PyObject *args)
{
    const char* a0;
    const char* a1;
    int a2;
    int a3;
    if (!PyArg_ParseTuple(args, "sspp", &a0, &a1, &a2, &a3)) return NULL;
    return with(self, [&](Window& w) { w.title(a0, a1, a2 != 0, a3 != 0); });
}

PyObject*
Window_write_file
(WindowObject *self, PyObject *args)
{
    const char* a0;
    const char* a1;
    if (!PyArg_ParseTuple(args, "ss", &a0, &a1)) return NULL;
    return with(self, [&](Window& w) { w.write_file(a0, a1); });
}

PyObject*
Window_problems
(WindowObject *self, PyObject *args)
{
    const char* a0;
    PyObject* a1;
    if (!PyArg_ParseTuple(args, "sO", &a0, &a1)) return NULL;
    return with(self, [&](Window& w) { w.problems(a0, each_of<Problem>(a1, [](PyObject* one)
    {
        Problem problem;
        const char* text;
        if (!PyArg_ParseTuple(one, "ls", &problem.line, &text)) throw PythonError();
        problem.text = text;
        return problem;
    })); });
}

PyObject*
Window_offer
(WindowObject *self, PyObject *args)
{
    long a0;
    PyObject* a1;
    if (!PyArg_ParseTuple(args, "lO", &a0, &a1)) return NULL;
    return with(self, [&](Window& w) { w.offer(a0, each_of<Offer>(a1, [](PyObject* one)
    {
        const char *label, *insert, *what, *detail;
        if (!PyArg_ParseTuple(one, "ssss", &label, &insert, &what, &detail)) throw PythonError();
        return Offer{label, insert, what, detail};
    })); });
}

PyObject*
Window_hint
(WindowObject *self, PyObject *args)
{
    const char* a0;
    const char* a1;
    if (!PyArg_ParseTuple(args, "ss", &a0, &a1)) return NULL;
    return with(self, [&](Window& w) { w.hint(a0, a1); });
}

PyObject*
Window_words
(WindowObject *self, PyObject *args)
{
    PyObject* a0;
    if (!PyArg_ParseTuple(args, "O", &a0)) return NULL;
    return with(self, [&](Window& w) { w.words(each_of<std::string>(a0, text_of)); });
}

std::vector<Node> nodes_of(PyObject* list)
{
    return each_of<Node>(list, [](PyObject* one)
    {
        const char *id, *title, *note;
        int depth, wrong;
        PyObject* add;
        if (!PyArg_ParseTuple(one, "sssipO", &id, &title, &note, &depth, &wrong, &add)) throw PythonError();
        return Node{id, title, note, depth, wrong != 0, pairs_of(add)};
    });
}

std::vector<Setting> settings_of(PyObject* list)
{
    return each_of<Setting>(list, [](PyObject* one)
    {
        const char *name, *label, *kind, *value, *usual, *unit, *help;
        PyObject *choices, *words;
        if (!PyArg_ParseTuple(one, "sssssssOO", &name, &label, &kind, &value, &usual, &unit, &help, &choices, &words)) throw PythonError();
        return Setting{name, label, kind, value, usual, unit, help, texts_of(choices), texts_of(words)};
    });
}

PyObject*
Window_tree
(WindowObject *self, PyObject *args)
{
    PyObject* list;
    const char* chosen;
    if (!PyArg_ParseTuple(args, "Os", &list, &chosen)) return NULL;
    return with(self, [&](Window& w) { w.tree(nodes_of(list), chosen); });
}

PyObject*
Window_form
(WindowObject *self, PyObject *args)
{
    const char *title, *text;
    PyObject* list;
    if (!PyArg_ParseTuple(args, "ssO", &title, &text, &list)) return NULL;
    return with(self, [&](Window& w) { w.form(title, text, settings_of(list)); });
}

PyObject*
Window_sheet
(WindowObject *self, PyObject *args)
{
    const char *title, *chosen, *head, *text;
    PyObject *pages, *list;
    int open;
    if (!PyArg_ParseTuple(args, "sOsssOp", &title, &pages, &chosen, &head, &text, &list, &open)) return NULL;
    return with(self, [&](Window& w) { w.sheet(title, nodes_of(pages), chosen, head, text, settings_of(list), open != 0); });
}

PyObject*
Window_log
(WindowObject *self, PyObject *args)
{
    const char* line;
    int wrong = 0;
    if (!PyArg_ParseTuple(args, "s|p", &line, &wrong)) return NULL;
    return with(self, [&](Window& w) { w.log(line, wrong != 0); });
}

PyObject*
Window_parts
(WindowObject *self, PyObject *args)
{
    PyObject* a0;
    if (!PyArg_ParseTuple(args, "O", &a0)) return NULL;
    return with(self, [&](Window& w) { w.parts(parts_of(a0)); });
}

PyObject*
Window_files
(WindowObject *self, PyObject *args)
{
    PyObject* a0;
    if (!PyArg_ParseTuple(args, "O", &a0)) return NULL;
    return with(self, [&](Window& w) { w.files(parts_of(a0)); });
}

PyObject*
Window_side
(WindowObject *self, PyObject *args)
{
    int a0;
    if (!PyArg_ParseTuple(args, "p", &a0)) return NULL;
    return with(self, [&](Window& w) { w.side(a0 != 0); });
}

PyObject*
Window_point
(WindowObject *self, PyObject *args)
{
    const char* a0;
    long a1;
    long a2;
    if (!PyArg_ParseTuple(args, "sll", &a0, &a1, &a2)) return NULL;
    return with(self, [&](Window& w) { w.point(a0, a1, a2); });
}

PyObject*
Window_act
(WindowObject *self, PyObject *args)
{
    const char* a0;
    if (!PyArg_ParseTuple(args, "s", &a0)) return NULL;
    return with(self, [&](Window& w) { w.act(a0); });
}

PyObject*
Window_say
(WindowObject *self, PyObject *args)
{
    PyObject* a0;
    if (!PyArg_ParseTuple(args, "O", &a0)) return NULL;
    return with(self, [&](Window& w) { w.say(pairs_of(a0)); });
}

PyObject*
Window_layout
(WindowObject *self, PyObject *)
{
    std::string held;
    const Ref done(with(self, [&](Window& w) { held = w.layout(); }));
    return done ? PyUnicode_FromStringAndSize(held.data(), static_cast<Py_ssize_t>(held.size())) : NULL;
}

PyObject*
Window_shown
(WindowObject *self, PyObject *)
{
    std::string held;
    const Ref done(with(self, [&](Window& w) { held = w.shown(); }));
    return done ? PyUnicode_FromStringAndSize(held.data(), static_cast<Py_ssize_t>(held.size())) : NULL;
}

PyObject*
Window_read
(WindowObject *self, PyObject *key)
{
    std::string held;
    const Ref done(with(self, [&](Window& w) { held = w.read(text_of(key)); }));
    return done ? PyUnicode_FromStringAndSize(held.data(), static_cast<Py_ssize_t>(held.size())) : NULL;
}

PyObject*
Window_get_status
(WindowObject *self, void *)
{
    return PyUnicode_FromString(self->window ? self->window->status().c_str() : "");
}

PyObject*
Window_get_trouble
(WindowObject *self, void *)
{
    return PyUnicode_FromString(self->window ? self->window->trouble().c_str() : "");
}

// ── without a window ─────────────────────────────────────────────────────

namespace {

template <typename F>
PyObject* picture(int width, int height, F&& draw)
{
    if (width < 1 || height < 1) throw std::invalid_argument("a picture has a width and a height");
    std::vector<unsigned char> pixels;
    {
        const LibM00nnyNoGILScope without;
        const OffscreenContext context;
        const Framebuffer target(width, height);
        const Framebuffer::Bound bound(target);
        draw();
        pixels = target.read();
    }
    return checked(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(pixels.data()), static_cast<Py_ssize_t>(pixels.size())));
}

} // namespace

PyObject*
Gui_render_field
(PyObject *, PyObject *args, PyObject *kwds)
{
    static const char* names[] = {"values", "width", "height", "magnitude", "scale", "phase", "colors", NULL};
    PyObject *values, *colors = NULL;
    int width, height, magnitude = 0;
    float scale = 0.0f, phase = 0.0f;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "Oii|pffO", const_cast<char**>(names), &values, &width, &height, &magnitude, &scale, &phase, &colors)) return NULL;
    return guarded(static_cast<PyObject*>(NULL), [&]
    {
        const std::shared_ptr<const FieldImage> image = image_of(values);
        const std::vector<float> own = palette_of(colors);
        return picture(width, height, [&]
        {
            FieldView view;
            view.magnitude = magnitude != 0;
            view.scale = scale, view.colors = own;
            view.set(image);
            view.draw(width, height, phase);
            view.release();
        });
    });
}

PyObject*
Gui_render_curves
(PyObject *, PyObject *args, PyObject *kwds)
{
    static const char* names[] = {"curves", "width", "height", NULL};
    PyObject *curves;
    int width, height;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "Oii", const_cast<char**>(names), &curves, &width, &height)) return NULL;
    return guarded(static_cast<PyObject*>(NULL), [&]
    {
        Plot plot;
        plot.curves = curves_of(curves);
        plot.measure();
        plot.right = static_cast<float>(width), plot.bottom = static_cast<float>(height);
        return picture(width, height, [&]
        {
            PlotView view;
            view.draw(plot, width, height, 1.0f, {0.15f, 0.15f, 0.15f});
            view.release();
        });
    });
}

PyMODINIT_FUNC
PyInit__gui
(void)
{
    if (PyType_Ready(&WindowType) < 0) return NULL;
    PyObject *m = LibM00nnyCreateModule(&Gui_Module);
    if (m == NULL) return NULL;
#ifdef LIBM00NNY_GTK
    const int windows = 1;
#else
    const int windows = 0;
#endif
    if (PyModule_AddObjectRef(m, "Window", reinterpret_cast<PyObject*>(&WindowType)) < 0
        || PyModule_AddObjectRef(m, "HAS_WINDOWS", windows ? Py_True : Py_False) < 0) { Py_DECREF(m); return NULL; }
    return m;
}
