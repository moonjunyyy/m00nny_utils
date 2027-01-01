#ifndef LIBM00NNY_GUI_H
#define LIBM00NNY_GUI_H

#include "common/common.h"
#include "common/macros.h"

#include "curves.h"
#include "field.h"
#include "window.h"

/* m00nny_utils.gui._gui: what gui/window.py and gui/picture.py call. The work is in the classes of window.h, field.h, curves.h. */
struct WindowObject
{
    PyObject_HEAD
    m00nny::gui::Window* window;
    PyObject *on_change, *on_pick, *on_point, *on_file, *on_event;
};

extern "C" {

int       Window_init        (WindowObject *self, PyObject *args, PyObject *kwds);
int       Window_traverse    (WindowObject *self, visitproc visit, void *arg);
int       Window_clear       (WindowObject *self);
void      Window_dealloc     (WindowObject *self);
PyObject* Window_run         (WindowObject *self, PyObject *ignored);
PyObject* Window_quit        (WindowObject *self, PyObject *ignored);
PyObject* Window_field       (WindowObject *self, PyObject *values);
PyObject* Window_magnitude   (WindowObject *self, PyObject *on);
PyObject* Window_scale       (WindowObject *self, PyObject *value);
PyObject* Window_legend      (WindowObject *self, PyObject *args);
PyObject* Window_span        (WindowObject *self, PyObject *args);
PyObject* Window_segments    (WindowObject *self, PyObject *values);
PyObject* Window_labels      (WindowObject *self, PyObject *list);
PyObject* Window_mark        (WindowObject *self, PyObject *args);
PyObject* Window_text        (WindowObject *self, PyObject *name);
PyObject* Window_held        (WindowObject *self, PyObject *none);
PyObject* Window_glyph       (WindowObject *self, PyObject *args);
PyObject* Window_ask_file    (WindowObject *self, PyObject *title);
PyObject* Window_turning     (WindowObject *self, PyObject *seconds);
PyObject* Window_curves      (WindowObject *self, PyObject *list);
PyObject* Window_marker      (WindowObject *self, PyObject *x);
PyObject* Window_status      (WindowObject *self, PyObject *text);
PyObject* Window_save        (WindowObject *self, PyObject *path);
PyObject* Window_show_only   (WindowObject *self, PyObject *names);
PyObject* Window_summary     (WindowObject *self, PyObject *args);
PyObject* Window_axes        (WindowObject *self, PyObject *args);
PyObject* Window_step        (WindowObject *self, PyObject *name);
PyObject* Window_set         (WindowObject *self, PyObject *args, PyObject *kwds);
PyObject* Window_submit      (WindowObject *self, PyObject *args);
PyObject* Window_cancelled   (PyObject *ignored, PyObject *none);
PyObject* Window_menus      (WindowObject *self, PyObject *args);
PyObject* Window_tick       (WindowObject *self, PyObject *args);
PyObject* Window_tools      (WindowObject *self, PyObject *args);
PyObject* Window_actions    (WindowObject *self, PyObject *args);
PyObject* Window_arrange    (WindowObject *self, PyObject *args);
PyObject* Window_letters       (WindowObject *self, PyObject *args);
PyObject* Window_ask        (WindowObject *self, PyObject *args);
PyObject* Window_question   (WindowObject *self, PyObject *args);
PyObject* Window_open       (WindowObject *self, PyObject *args);
PyObject* Window_close      (WindowObject *self, PyObject *args);
PyObject* Window_show       (WindowObject *self, PyObject *args);
PyObject* Window_title      (WindowObject *self, PyObject *args);
PyObject* Window_write_file (WindowObject *self, PyObject *args);
PyObject* Window_problems   (WindowObject *self, PyObject *args);
PyObject* Window_offer      (WindowObject *self, PyObject *args);
PyObject* Window_hint       (WindowObject *self, PyObject *args);
PyObject* Window_words      (WindowObject *self, PyObject *args);
PyObject* Window_tree        (WindowObject *self, PyObject *args);
PyObject* Window_form        (WindowObject *self, PyObject *args);
PyObject* Window_log         (WindowObject *self, PyObject *args);
PyObject* Window_sheet       (WindowObject *self, PyObject *args);
PyObject* Window_parts      (WindowObject *self, PyObject *args);
PyObject* Window_files      (WindowObject *self, PyObject *args);
PyObject* Window_side       (WindowObject *self, PyObject *args);
PyObject* Window_point         (WindowObject *self, PyObject *args);
PyObject* Window_act        (WindowObject *self, PyObject *args);
PyObject* Window_say        (WindowObject *self, PyObject *args);
PyObject* Window_layout     (WindowObject *self, PyObject *none);
PyObject* Window_shown      (WindowObject *self, PyObject *none);
PyObject* Window_read       (WindowObject *self, PyObject *key);
PyObject* Window_get_status  (WindowObject *self, void *closure);
PyObject* Window_get_trouble (WindowObject *self, void *closure);
PyObject* Window_palette    (WindowObject *self, PyObject *colors);
PyObject* Window_look       (WindowObject *self, PyObject *args);
PyObject* Gui_render_field   (PyObject *module, PyObject *args, PyObject *kwds);
PyObject* Gui_render_curves  (PyObject *module, PyObject *args, PyObject *kwds);

} // extern "C"

static PyMethodDef Window_methods[] =
{
    {"run",       (PyCFunction)Window_run,       METH_NOARGS,  "Shows the window until it is closed. By the thread that made it."},
    {"quit",      (PyCFunction)Window_quit,      METH_NOARGS,  "Ends run. This and the rest may be called from any thread."},
    {"field",     (PyCFunction)Window_field,     METH_O,       "Shows a field: rows of real or complex numbers, the lowest first; NaN is solid."},
    {"magnitude", (PyCFunction)Window_magnitude, METH_O,       "Shows the size of the field, or one phase of it."},
    {"scale",     (PyCFunction)Window_scale,     METH_O,       "The value that takes the end of the colours; 0: each field's own."},
    {"legend",    (PyCFunction)Window_legend,    METH_VARARGS, "(title, low, middle, high, unit): what the colours mean, over the field."},
    {"span",      (PyCFunction)Window_span,      METH_VARARGS, "(x0, x1, y0, y1, ruler, unit, per): where the field lies; ruler: with numbers along its edges, `per` of the unit for a length of 1."},
    {"segments",  (PyCFunction)Window_segments,  METH_O,       "Lines over the field: rows of x, y, x, y, how dark, 32-bit."},
    {"labels",    (PyCFunction)Window_labels,    METH_O,       "Words on the field: (x, y, text) each, about that place."},
    {"mark",      (PyCFunction)Window_mark,      METH_VARARGS, "(name, first, last): lines of a text control that stand out; first -1: none."},
    {"text",      (PyCFunction)Window_text,      METH_O,       "What a text control reads now, taken or not. By the window's thread."},
    {"held",      (PyCFunction)Window_held,      METH_NOARGS,  "'shift', 'ctrl', 'alt', with + between: the keys held as the button was last pressed or moved. By the window's thread."},
    {"glyph",     (PyCFunction)Window_glyph,     METH_VARARGS, "(name, choice or -1, strokes): the small picture of a control; a stroke is (points, width, fill, color or None)."},
    {"ask_file",  (PyCFunction)Window_ask_file,  METH_O,       "Lets the user choose a file; on_file hears of it, as of one dropped on the window."},
    {"turning",   (PyCFunction)Window_turning,   METH_O,       "Seconds of one turn of the phase; 0 holds it still."},
    {"curves",    (PyCFunction)Window_curves,    METH_O,       "Shows curves: (x, y, name) each."},
    {"marker",    (PyCFunction)Window_marker,    METH_O,       "Marks an x on the curves, or None."},
    {"status",    (PyCFunction)Window_status,    METH_O,       "Says a line under the curves."},
    {"save",      (PyCFunction)Window_save,      METH_O,       "Writes the window as it looks to a PNG file."},
    {"show_only", (PyCFunction)Window_show_only, METH_O,       "Hides every control but these."},
    {"summary",   (PyCFunction)Window_summary,   METH_VARARGS, "(group, text): what a step is set to, under its title."},
    {"axes",      (PyCFunction)Window_axes,      METH_VARARGS, "(x label, y label) of the curves."},
    {"step",      (PyCFunction)Window_step,      METH_O,       "Chooses a step of the panel."},
    {"set",       (PyCFunction)(void(*)(void))Window_set, METH_VARARGS | METH_KEYWORDS, "Sets a control; tell: on_change hears of it."},
    {"submit",    (PyCFunction)Window_submit,    METH_VARARGS, "submit(worker, work): work() runs in the worker's thread, unless a newer one comes first."},
    {"cancelled", (PyCFunction)Window_cancelled, METH_NOARGS | METH_STATIC, "Inside a worker's work: has a newer one come?"},
    {"menus",     (PyCFunction)Window_menus,      METH_VARARGS, "The menus: (label, items) each; an item is None (a line), (label, items) or (id, label, keys, state); state -1: nothing to tick."},
    {"tick",      (PyCFunction)Window_tick,       METH_VARARGS, "(id, on): of a menu."},
    {"tools",     (PyCFunction)Window_tools,      METH_VARARGS, "The buttons over everything: (id, label, help, strokes) each, or None: a gap."},
    {"actions",   (PyCFunction)Window_actions,    METH_VARARGS, "Buttons over the picture for what can be moved: (id, label, on) each."},
    {"arrange",   (PyCFunction)Window_arrange,    METH_VARARGS, "Puts the panes where layout() said they were."},
    {"palette",   (PyCFunction)Window_palette,    METH_O,       "The colours of the field, r g b of 9 places from low to high; none: those of the theme."},
    {"dress",     (PyCFunction)Window_look,       METH_VARARGS, "(dark, face, face of the script) of all windows."},
    {"letters",    (PyCFunction)Window_letters,       METH_VARARGS, "(names under the glyphs, points of the script's letters)."},
    {"ask",       (PyCFunction)Window_ask,        METH_VARARGS, "('save' or 'folder', title, where to begin): on_event hears of the path."},
    {"question",  (PyCFunction)Window_question,   METH_VARARGS, "(id, text, detail, answers): on_event('answer', id, which); the last is that of who closes it."},
    {"open",      (PyCFunction)Window_open,       METH_VARARGS, "(key, title, text): one more file of the script's editor, or another text of it."},
    {"close",     (PyCFunction)Window_close,      METH_VARARGS, "A file of the editor."},
    {"show",      (PyCFunction)Window_show,       METH_VARARGS, "A file of the editor."},
    {"title",     (PyCFunction)Window_title,      METH_VARARGS, "(key, title, changed, main)."},
    {"write_file",(PyCFunction)Window_write_file, METH_VARARGS, "(key, text): so that it can be gone back from."},
    {"problems",  (PyCFunction)Window_problems,   METH_VARARGS, "(key, [(line, what), ..])."},
    {"offer",     (PyCFunction)Window_offer,      METH_VARARGS, "(from, [(label, insert, what, detail), ..]): what may stand where the cursor is."},
    {"hint",      (PyCFunction)Window_hint,       METH_VARARGS, "(markup, what is wrong): under the script."},
    {"words",     (PyCFunction)Window_words,      METH_VARARGS, "Words of the script that are coloured."},
    {"tree",      (PyCFunction)Window_tree,       METH_VARARGS, "([(id, title, note, depth, wrong, [(what, name), ..]), ..], chosen): what the simulation is made of."},
    {"form",      (PyCFunction)Window_form,       METH_VARARGS, "(title, text, [(name, label, kind, value, usual, unit, help, choices, words), ..]): the settings of what is chosen."},
    {"sheet",     (PyCFunction)Window_sheet,      METH_VARARGS, "(title, pages as of tree, which, its title, its text, its settings as of form, open): a window of its own beside it."},
    {"log",       (PyCFunction)Window_log,        METH_VARARGS, "(line, wrong): one more line of the log."},
    {"parts",     (PyCFunction)Window_parts,      METH_VARARGS, "(title, path, note, on, here) each: beside the script."},
    {"files",     (PyCFunction)Window_files,      METH_VARARGS, "(title, path, note, on, here) each: beside the script."},
    {"side",      (PyCFunction)Window_side,       METH_VARARGS, "Whether the lists beside the script are seen."},
    {"point",     (PyCFunction)Window_point,         METH_VARARGS, "(key, line, column): the cursor."},
    {"act",       (PyCFunction)Window_act,        METH_VARARGS, "undo, redo, cut, copy, paste, all, comment, find, copy_line, fold, unfold; field: the picture hears the keys."},
    {"say",       (PyCFunction)Window_say,        METH_VARARGS, "(name, words): of what is beside the script."},
    {"layout",    (PyCFunction)Window_layout,     METH_NOARGS,  "Where the panes are and how large. By the window's thread."},
    {"shown",     (PyCFunction)Window_shown,      METH_NOARGS,  "The key of the file that is seen. By the window's thread."},
    {"read",      (PyCFunction)Window_read,       METH_O,       "What a file of the editor reads now. By the window's thread."},
    {NULL, NULL, 0, NULL} /* sentinel */
};

static PyGetSetDef Window_getsetters[] =
{
    {"status_line", (getter)Window_get_status,  NULL, "The line of status as it reads now.", NULL},
    {"trouble",     (getter)Window_get_trouble, NULL, "What keeps something from being drawn; empty when nothing does.", NULL},
    {NULL} /* sentinel */
};

static PyTypeObject WindowType =
{
    .ob_base      = PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name      = "m00nny_utils.gui._gui.Window",
    .tp_basicsize = sizeof(WindowObject),
    .tp_dealloc   = (destructor)Window_dealloc,
    .tp_flags     = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC,
    .tp_doc       = "A window of a field, curves and controls.",
    .tp_traverse  = (traverseproc)Window_traverse,
    .tp_clear     = (inquiry)Window_clear,
    .tp_methods   = Window_methods,
    .tp_getset    = Window_getsetters,
    .tp_init      = (initproc)Window_init,
    .tp_new       = PyType_GenericNew,
};

static PyMethodDef Gui_functions[] =
{
    {"render_field",  (PyCFunction)(void(*)(void))Gui_render_field,  METH_VARARGS | METH_KEYWORDS, "A field as RGBA bytes, the top row first, without a window."},
    {"render_curves", (PyCFunction)(void(*)(void))Gui_render_curves, METH_VARARGS | METH_KEYWORDS, "The lines of curves as RGBA bytes (premultiplied), without a window."},
    {NULL, NULL, 0, NULL} /* sentinel */
};

static PyModuleDef Gui_Module =
{
    .m_base    = PyModuleDef_HEAD_INIT,
    .m_name    = "_gui",
    .m_doc     = "OpenGL pictures of fields and curves, and a GTK 4 window of them",
    .m_size    = -1,
    .m_methods = Gui_functions,
};

#endif // LIBM00NNY_GUI_H
