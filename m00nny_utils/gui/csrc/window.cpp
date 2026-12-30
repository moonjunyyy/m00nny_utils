#include "window.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>

#include "worker.h"

#ifdef LIBM00NNY_GTK
#include <gtk/gtk.h>

namespace m00nny::gui {

namespace {

constexpr int GLYPH = 34, TILES_IN_ROW = 4, MOST_IN_ROW = 6;
constexpr int PLOT_HEIGHT = 220, PANEL_WIDTH = 340, MARGIN = 14, SETTLE = 60, BEAT = 200;   // pixels; milliseconds
constexpr double TURN = 6.283185307179586;

int digits_of(double step)
{
    char text[32];
    std::snprintf(text, sizeof text, "%.10f", step);
    std::string s(text);
    s.erase(s.find_last_not_of('0') + 1);
    return static_cast<int>(s.size() - s.find('.') - 1);
}

std::string number_text(double value)
{
    char text[32];
    std::snprintf(text, sizeof text, "%g", std::abs(value) < 1e-12 ? 0.0 : value);
    return text;
}

struct Free { void operator()(void* p) const { g_free(p); } };
struct Unref { void operator()(void* p) const { g_object_unref(p); } };
using Layout = std::unique_ptr<PangoLayout, Unref>;

Layout layout_of(GtkWidget* widget, const std::string& text) { return Layout(gtk_widget_create_pango_layout(widget, text.c_str())); }

std::pair<int, int> size_of(const Layout& layout)
{
    int w = 0, h = 0;
    pango_layout_get_pixel_size(layout.get(), &w, &h);
    return {w, h};
}

} // namespace

struct Window::State : std::enable_shared_from_this<Window::State>
{
    struct Entry
    {
        Control control;
        GtkWidget *row = nullptr, *widget = nullptr, *lines = nullptr;
        GtkAdjustment* number = nullptr;
        std::map<int, std::vector<Stroke>> glyphs;
        long line = -1;                 // of a text, that the cursor is on
        std::map<int, GtkWidget*> pictures;     // where each is drawn
        std::vector<GtkWidget*> tiles;
        State* state = nullptr;
    };

    Window* owner = nullptr;
    WindowOptions options;
    GtkWidget *window = nullptr, *field_area = nullptr, *field_text = nullptr, *plot_area = nullptr, *plot_text = nullptr, *status_label = nullptr;
    GMainLoop* loop = nullptr;
    std::map<std::string, Entry> entries;
    GtkWidget *steps = nullptr, *pages = nullptr;           // the list of the groups, and the settings of each
    std::map<std::string, GtkWidget*> summaries, step_rows;
    double pointer_x = -1, pointer_y = -1;                  // over the field, or below 0

    FieldView field_view;
    PlotView plot_view;
    Plot plot;
    bool plot_shown = false;

    Legend legend;
    Span span;
    std::vector<Segment> segments;
    std::vector<Label> labels;
    std::string held;               // keys, at the last press or move of the button

    double turn = 0.0, phase = 0.0;
    gint64 last_frame = 0;
    guint tick = 0, settle = 0;
    Changes changes;
    bool quiet = false;

    std::mutex workers_mutex;
    std::map<std::string, std::shared_ptr<Worker>> workers;
    bool closed = false;                // with workers_mutex: no worker starts after the end

    mutable std::mutex text_mutex;
    std::string status_text, trouble_text;

    // ── from any thread to the window's ──

    struct Post
    {
        std::shared_ptr<State> state;
        std::function<void(State&)> act;
        Worker::Ticket ticket;
        std::shared_ptr<Worker> worker; // keeps what the ticket points at
    };

    void post(std::function<void(State&)> act)
    {
        auto* one = new Post{shared_from_this(), std::move(act), Worker::current(), nullptr};
        if (one->ticket.worker)
        {
            std::lock_guard<std::mutex> lock(workers_mutex);
            for (const auto& [name, worker] : workers)
                if (worker.get() == one->ticket.worker) one->worker = worker;
            if (!one->worker) one->ticket = {};     // another window's worker
        }
        g_idle_add_full(G_PRIORITY_DEFAULT, [](gpointer data) -> gboolean
        {
            const Post& post = *static_cast<Post*>(data);
            if (post.state->window && !post.ticket.cancelled()) post.state->guard([&] { post.act(*post.state); });
            return G_SOURCE_REMOVE;
        }, one, [](gpointer data) { delete static_cast<Post*>(data); });
    }

    // No exception may pass through GTK: it is said in the status line instead, for as long as the window is open.
    template <typename F>
    void guard(F&& act)
    {
        try { act(); }
        catch (const std::exception& error) { fail(error.what()); }
    }

    void fail(const std::string& what)
    {
        {
            std::lock_guard<std::mutex> lock(text_mutex);
            if (trouble_text == what) return;
            trouble_text = what;
        }
        show_text();
    }

    void show_text()
    {
        if (!status_label) return;
        std::string text;
        {
            std::lock_guard<std::mutex> lock(text_mutex);
            text = status_text + (status_text.empty() || trouble_text.empty() ? "" : " ") + trouble_text;
        }
        gtk_label_set_text(GTK_LABEL(status_label), text.c_str());
    }

    // ── what the user sets ──

    void changed(const std::string& name, Value value)
    {
        if (quiet) return;
        const auto same = std::find_if(changes.begin(), changes.end(), [&](const auto& c) { return c.first == name; });
        if (same != changes.end()) same->second = std::move(value);
        else changes.emplace_back(name, std::move(value));
        if (settle) return;             // told together, and also while a slider is still moving
        settle = g_timeout_add(SETTLE, [](gpointer data) -> gboolean
        {
            State& state = *static_cast<State*>(data);
            state.settle = 0;
            const Changes now = std::exchange(state.changes, {});
            if (state.owner->on_change) state.guard([&] { state.owner->on_change(now); });
            return G_SOURCE_REMOVE;
        }, this);
    }

    // ── glyphs ──

    GtkWidget* glyph_area(Entry& entry, int choice)
    {
        GtkWidget* area = gtk_drawing_area_new();
        gtk_drawing_area_set_content_width(GTK_DRAWING_AREA(area), GLYPH);
        gtk_drawing_area_set_content_height(GTK_DRAWING_AREA(area), GLYPH);
        gtk_widget_set_halign(area, GTK_ALIGN_CENTER);
        gtk_widget_set_valign(area, GTK_ALIGN_CENTER);
        g_object_set_data(G_OBJECT(area), "choice", GINT_TO_POINTER(choice));
        gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(area), [](GtkDrawingArea* a, cairo_t* cr, int w, int h, gpointer data)
        {
            const Entry& e = *static_cast<Entry*>(data);
            const auto found = e.glyphs.find(GPOINTER_TO_INT(g_object_get_data(G_OBJECT(a), "choice")));
            if (found == e.glyphs.end()) return;
            GdkRGBA ink;
            gtk_widget_get_color(GTK_WIDGET(a), &ink);
            cairo_set_line_cap(cr, CAIRO_LINE_CAP_ROUND);
            cairo_set_line_join(cr, CAIRO_LINE_JOIN_ROUND);
            for (const Stroke& stroke : found->second)
            {
                for (std::size_t i = 0; i + 1 < stroke.points.size(); i += 2) cairo_line_to(cr, stroke.points[i] * w, (1 - stroke.points[i + 1]) * h);
                if (stroke.color) cairo_set_source_rgb(cr, (*stroke.color)[0], (*stroke.color)[1], (*stroke.color)[2]);
                else gdk_cairo_set_source_rgba(cr, &ink);
                cairo_set_line_width(cr, stroke.width);
                if (stroke.fill) cairo_fill(cr);
                else cairo_stroke(cr);
            }
        }, &entry, nullptr);
        entry.pictures[choice] = area;
        return area;
    }

    void glyph(const std::string& name, int choice, std::vector<Stroke> strokes)
    {
        const auto found = entries.find(name);
        if (found == entries.end()) throw std::runtime_error("there is no control named " + name);
        found->second.glyphs[choice] = std::move(strokes);
        if (const auto area = found->second.pictures.find(choice); area != found->second.pictures.end()) gtk_widget_queue_draw(area->second);
    }

    GtkWidget* tiles_for(Entry& entry)
    {
        GtkWidget* grid = gtk_grid_new();
        gtk_grid_set_column_homogeneous(GTK_GRID(grid), TRUE);
        gtk_grid_set_column_spacing(GTK_GRID(grid), 4);
        gtk_grid_set_row_spacing(GTK_GRID(grid), 4);
        const int count = static_cast<int>(entry.control.choices.size()), across = count <= MOST_IN_ROW || entry.control.group == "bar" ? count : TILES_IN_ROW;
        for (int i = 0; i < count; i++)
        {
            GtkWidget *tile = gtk_toggle_button_new(), *inside = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0), *name = gtk_label_new(nullptr);
            const std::unique_ptr<char, Free> small(g_markup_printf_escaped("<small>%s</small>", entry.control.choices[i].c_str()));
            gtk_label_set_markup(GTK_LABEL(name), small.get());
            gtk_box_append(GTK_BOX(inside), glyph_area(entry, i));
            gtk_box_append(GTK_BOX(inside), name);
            gtk_button_set_child(GTK_BUTTON(tile), inside);
            gtk_widget_add_css_class(tile, "m00nny-tile");
            if (i) gtk_toggle_button_set_group(GTK_TOGGLE_BUTTON(tile), GTK_TOGGLE_BUTTON(entry.tiles[0]));
            entry.tiles.push_back(tile);
            gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tile), i == std::get<long>(entry.control.value));
            g_object_set_data(G_OBJECT(tile), "choice", GINT_TO_POINTER(i));
            g_signal_connect(tile, "toggled", G_CALLBACK(+[](GtkToggleButton* t, Entry* e)
            {
                if (gtk_toggle_button_get_active(t)) e->state->changed(e->control.name, static_cast<long>(GPOINTER_TO_INT(g_object_get_data(G_OBJECT(t), "choice"))));
            }), &entry);
            gtk_grid_attach(GTK_GRID(grid), tile, i % across, i / across, 1, 1);
        }
        return grid;
    }

    // a slider by factors runs over the logarithm of its value
    static double to_slider(const Control& c, double value) { return c.log ? std::log10(value) : value; }

    static std::string lines_of(const Entry& entry)
    {
        GtkTextBuffer* buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(entry.lines));
        GtkTextIter first, last;
        gtk_text_buffer_get_bounds(buffer, &first, &last);
        const std::unique_ptr<char, Free> text(gtk_text_buffer_get_text(buffer, &first, &last, FALSE));
        return text.get();
    }

    // A new line begins under the one before, four places farther in after a colon; a tab is four places.
    static void mark(GtkTextView* view, long first, long last)
    {
        GtkTextBuffer* buffer = gtk_text_view_get_buffer(view);
        GtkTextIter a, b;
        gtk_text_buffer_get_bounds(buffer, &a, &b);
        gtk_text_buffer_remove_tag_by_name(buffer, "marked", &a, &b);
        if (first < 0) return;
        gtk_text_buffer_get_iter_at_line(buffer, &a, static_cast<int>(first));
        gtk_text_buffer_get_iter_at_line(buffer, &b, static_cast<int>(last));
        if (!gtk_text_iter_ends_line(&b)) gtk_text_iter_forward_to_line_end(&b);
        gtk_text_buffer_apply_tag_by_name(buffer, "marked", &a, &b);
        gtk_text_view_scroll_to_iter(view, &a, 0.1, FALSE, 0, 0);
    }

    static std::string named(guint key, GdkModifierType held)
    {
        const char* name = gdk_keyval_name(gdk_keyval_to_lower(key));
        std::string all;
        if (held & (GDK_CONTROL_MASK | GDK_META_MASK)) all += "ctrl+";
        if (held & GDK_SHIFT_MASK) all += "shift+";
        if (held & GDK_ALT_MASK) all += "alt+";
        return all + (name ? name : "");
    }

    static gboolean indent(GtkTextView* view, bool line)
    {
        GtkTextBuffer* buffer = gtk_text_view_get_buffer(view);
        std::string put = "    ";
        gtk_text_buffer_delete_selection(buffer, TRUE, TRUE);
        if (line)
        {
            GtkTextIter from, to;
            gtk_text_buffer_get_iter_at_mark(buffer, &to, gtk_text_buffer_get_insert(buffer));
            from = to;
            gtk_text_iter_set_line_offset(&from, 0);
            const std::unique_ptr<char, Free> held(gtk_text_buffer_get_text(buffer, &from, &to, FALSE));
            const std::string before = held.get();
            const std::size_t in = std::min(before.find_first_not_of(' '), before.size()), last = before.find_last_not_of(' ');
            put = "\n" + std::string(in, ' ') + (last != std::string::npos && before[last] == ':' ? "    " : "");
        }
        gtk_text_buffer_insert_at_cursor(buffer, put.c_str(), -1);
        gtk_text_view_scroll_mark_onscreen(view, gtk_text_buffer_get_insert(buffer));
        return TRUE;
    }

    // Colours for comments, words in quotation marks, numbers and what is called: they read alike in a script and in the text of a scene.
    static void painted(GtkTextBuffer* buffer)
    {
        static const struct { const char *name, *color; } kinds[] = {{"comment", "#7a7f87"}, {"quoted", "#2f7d4f"}, {"number", "#a3472c"}, {"word", "#2a5da8"}};
        for (const auto& kind : kinds) gtk_text_buffer_create_tag(buffer, kind.name, "foreground", kind.color, nullptr);
        gtk_text_buffer_create_tag(buffer, "marked", "paragraph-background", "#dfeafc", nullptr);
        const auto paint = +[](GtkTextBuffer* b, gpointer)
        {
            static const std::vector<std::string> words = {"for", "in", "if", "elif", "else", "def", "return", "while", "import", "from", "as", "and", "or", "not", "lambda", "with", "True", "False", "None"};
            GtkTextIter first, last;
            gtk_text_buffer_get_bounds(b, &first, &last);
            for (const auto& kind : kinds) gtk_text_buffer_remove_tag_by_name(b, kind.name, &first, &last);
            const std::unique_ptr<char, Free> held(gtk_text_buffer_get_text(b, &first, &last, FALSE));
            const std::string text = held.get();
            const auto letter = [](char c) { return std::isalpha(static_cast<unsigned char>(c)) || c == '_'; };
            const auto digit = [](char c) { return c >= '0' && c <= '9'; };
            const auto tag = [&](std::size_t from, std::size_t to, const char* name)
            {
                GtkTextIter a, z;
                gtk_text_buffer_get_iter_at_offset(b, &a, static_cast<int>(g_utf8_strlen(text.c_str(), static_cast<gssize>(from))));
                gtk_text_buffer_get_iter_at_offset(b, &z, static_cast<int>(g_utf8_strlen(text.c_str(), static_cast<gssize>(to))));
                gtk_text_buffer_apply_tag_by_name(b, name, &a, &z);
            };
            for (std::size_t i = 0; i < text.size();)
            {
                std::size_t j = i + 1;
                if (text[i] == '#') { j = std::min(text.find('\n', i), text.size()); tag(i, j, "comment"); }
                else if (text[i] == '"' || text[i] == '\'')
                {
                    while (j < text.size() && text[j] != text[i] && text[j] != '\n') j++;
                    j = std::min(j + 1, text.size());
                    tag(i, j, "quoted");
                }
                else if (letter(text[i]))
                {
                    while (j < text.size() && (letter(text[j]) || digit(text[j]))) j++;
                    if (std::find(words.begin(), words.end(), text.substr(i, j - i)) != words.end()) tag(i, j, "word");
                }
                else if (digit(text[i]))
                {
                    while (j < text.size() && (digit(text[j]) || text[j] == '.' || text[j] == 'e')) j++;
                    tag(i, j, "number");
                }
                i = j;
            }
        };
        g_signal_connect(buffer, "changed", G_CALLBACK(paint), nullptr);
        paint(buffer, nullptr);
    }

    GtkWidget* widget_for(Entry& entry)
    {
        const Control& c = entry.control;
        entry.state = this;
        switch (c.kind)
        {
        case Control::SWITCH:
        {
            GtkWidget* widget = gtk_switch_new();
            gtk_switch_set_active(GTK_SWITCH(widget), std::get<bool>(c.value));
            gtk_widget_set_valign(widget, GTK_ALIGN_CENTER);
            g_signal_connect(widget, "notify::active", G_CALLBACK(+[](GtkSwitch* w, GParamSpec*, Entry* e)
                { e->state->changed(e->control.name, static_cast<bool>(gtk_switch_get_active(w))); }), &entry);
            return widget;
        }
        case Control::CHOICE:
        {
            if (c.tiles) return tiles_for(entry);
            std::vector<const char*> names;
            for (const std::string& choice : c.choices) names.push_back(choice.c_str());
            names.push_back(nullptr);
            GtkWidget* widget = gtk_drop_down_new_from_strings(names.data());
            gtk_drop_down_set_selected(GTK_DROP_DOWN(widget), static_cast<guint>(std::get<long>(c.value)));
            g_signal_connect(widget, "notify::selected", G_CALLBACK(+[](GtkDropDown* w, GParamSpec*, Entry* e)
                { e->state->changed(e->control.name, static_cast<long>(gtk_drop_down_get_selected(w))); }), &entry);
            return widget;
        }
        case Control::INTEGER:
        case Control::REAL:
        {
            const bool whole = c.kind == Control::INTEGER;
            const double step = c.step > 0 ? c.step : whole ? 1.0 : 0.01;
            const int digits = whole ? 0 : digits_of(step);
            const double value = whole ? static_cast<double>(std::get<long>(c.value)) : std::get<double>(c.value);
            const bool slides = c.low && c.high;
            const double low = c.low.value_or(-1e9), high = c.high.value_or(1e9);
            GtkAdjustment* adjustment = gtk_adjustment_new(slides ? to_slider(c, value) : value, slides ? to_slider(c, low) : low, slides ? to_slider(c, high) : high,
                                                           c.log ? 0.05 : step, c.log ? 0.3 : 10 * step, 0);
            entry.number = adjustment;
            // the number can be typed, whether it slides or not
            GtkWidget* typed = gtk_spin_button_new(adjustment, 0, static_cast<guint>(c.log ? 6 : digits));
            gtk_editable_set_width_chars(GTK_EDITABLE(typed), 6);
            gtk_editable_set_max_width_chars(GTK_EDITABLE(typed), slides ? 6 : 12);
            if (c.log)                      // it slides over the logarithm, and reads as the number
            {
                g_signal_connect(typed, "output", G_CALLBACK(+[](GtkSpinButton* w, gpointer) -> gboolean
                {
                    char text[32];
                    std::snprintf(text, sizeof text, "%.3g", std::pow(10.0, gtk_adjustment_get_value(gtk_spin_button_get_adjustment(w))));
                    gtk_editable_set_text(GTK_EDITABLE(w), text);
                    return TRUE;
                }), nullptr);
                g_signal_connect(typed, "input", G_CALLBACK(+[](GtkSpinButton* w, double* to, gpointer) -> int
                {
                    const double v = std::strtod(gtk_editable_get_text(GTK_EDITABLE(w)), nullptr);
                    if (!(v > 0)) return GTK_INPUT_ERROR;
                    *to = std::log10(v);
                    return TRUE;
                }), nullptr);
                char text[32];              // not by an update: it would read what was written before it knew of the logarithm
                std::snprintf(text, sizeof text, "%.3g", value);
                gtk_editable_set_text(GTK_EDITABLE(typed), text);
            }
            GtkWidget* widget = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
            if (slides)
            {
                GtkWidget* slider = gtk_scale_new(GTK_ORIENTATION_HORIZONTAL, adjustment);
                gtk_scale_set_draw_value(GTK_SCALE(slider), FALSE);
                gtk_range_set_round_digits(GTK_RANGE(slider), c.log ? 3 : digits);
                gtk_widget_set_hexpand(slider, TRUE);
                gtk_box_append(GTK_BOX(widget), slider);
            }
            gtk_box_append(GTK_BOX(widget), typed);
            if (!c.unit.empty())
            {
                GtkWidget* unit = gtk_label_new(c.unit.c_str());
                gtk_widget_add_css_class(unit, "dim-label");
                gtk_box_append(GTK_BOX(widget), unit);
            }
            g_signal_connect(adjustment, "value-changed", G_CALLBACK(+[](GtkAdjustment* a, Entry* e)
            {
                double v = gtk_adjustment_get_value(a);
                if (e->control.log)             // three digits are what is shown, and what is meant
                {
                    char text[32];
                    std::snprintf(text, sizeof text, "%.3g", std::pow(10.0, v));
                    return e->state->changed(e->control.name, std::clamp(std::strtod(text, nullptr), *e->control.low, *e->control.high));
                }
                if (e->control.kind == Control::INTEGER) return e->state->changed(e->control.name, std::lround(v));
                const double power = std::pow(10.0, digits_of(e->control.step > 0 ? e->control.step : 0.01));
                e->state->changed(e->control.name, std::round(v * power) / power);
            }), &entry);
            return widget;
        }
        case Control::BUTTON:
        {
            GtkWidget* widget = gtk_button_new_with_label(c.label.c_str());
            g_signal_connect(widget, "clicked", G_CALLBACK(+[](GtkButton*, Entry* e) { e->state->changed(e->control.name, true); }), &entry);
            return widget;
        }
        case Control::LINES:
        {
            GtkWidget* view = gtk_text_view_new();
            gtk_text_view_set_monospace(GTK_TEXT_VIEW(view), TRUE);
            gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(view), GTK_WRAP_WORD_CHAR);
            for (const auto margin : {gtk_text_view_set_left_margin, gtk_text_view_set_right_margin, gtk_text_view_set_top_margin, gtk_text_view_set_bottom_margin})
                margin(GTK_TEXT_VIEW(view), 6);
            gtk_text_buffer_set_text(gtk_text_view_get_buffer(GTK_TEXT_VIEW(view)), std::get<std::string>(c.value).c_str(), -1);
            GtkEventController* keys = gtk_event_controller_key_new();      // Ctrl+Enter takes it, as Enter does for one line
            gtk_event_controller_set_propagation_phase(keys, GTK_PHASE_CAPTURE);
            g_signal_connect(keys, "key-pressed", G_CALLBACK(+[](GtkEventControllerKey*, guint key, guint, GdkModifierType held, Entry* e) -> gboolean
            {
                const bool enter = key == GDK_KEY_Return || key == GDK_KEY_KP_Enter;
                const bool with = held & (GDK_CONTROL_MASK | GDK_META_MASK);
                if (!with && (enter || key == GDK_KEY_Tab)) return indent(GTK_TEXT_VIEW(e->lines), enter);
                if (!enter || !with) return FALSE;
                e->state->changed(e->control.name, lines_of(*e));
                return TRUE;
            }), &entry);
            gtk_widget_add_controller(view, keys);
            entry.lines = view;
            GtkWidget* scroll = gtk_scrolled_window_new();
            gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(scroll), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
            gtk_scrolled_window_set_has_frame(GTK_SCROLLED_WINDOW(scroll), TRUE);
            gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(scroll), view);
            gtk_widget_set_size_request(scroll, -1, 190);
            gtk_widget_set_vexpand(scroll, TRUE);
            painted(gtk_text_view_get_buffer(GTK_TEXT_VIEW(view)));
            g_signal_connect(gtk_text_view_get_buffer(GTK_TEXT_VIEW(view)), "notify::cursor-position", G_CALLBACK(+[](GObject* b, GParamSpec*, Entry* e)
            {
                State& state = *e->state;
                if (state.quiet || !state.owner || !state.owner->on_event || !gtk_widget_has_focus(e->lines)) return;
                GtkTextIter at;
                gtk_text_buffer_get_iter_at_mark(GTK_TEXT_BUFFER(b), &at, gtk_text_buffer_get_insert(GTK_TEXT_BUFFER(b)));
                const long line = gtk_text_iter_get_line(&at);
                if (std::exchange(e->line, line) != line) state.guard([&] { state.owner->on_event("cursor", e->control.name, line); });
            }), &entry);
            return scroll;
        }
        default:
        {
            GtkWidget* widget = gtk_entry_new();
            gtk_editable_set_text(GTK_EDITABLE(widget), std::get<std::string>(c.value).c_str());
            g_signal_connect(widget, "activate", G_CALLBACK(+[](GtkEntry* w, Entry* e)
                { e->state->changed(e->control.name, std::string(gtk_editable_get_text(GTK_EDITABLE(w)))); }), &entry);
            return widget;
        }
        }
    }

    void set(const std::string& name, const Value& value, bool tell)
    {
        const auto found = entries.find(name);
        if (found == entries.end()) throw std::runtime_error("there is no control named " + name);
        const Entry& entry = found->second;
        const bool before = std::exchange(quiet, !tell);
        switch (entry.control.kind)
        {
        case Control::SWITCH: gtk_switch_set_active(GTK_SWITCH(entry.widget), std::get<bool>(value)); break;
        case Control::CHOICE:
            if (entry.control.tiles) { gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(entry.tiles.at(static_cast<std::size_t>(std::get<long>(value)))), TRUE); break; }
            gtk_drop_down_set_selected(GTK_DROP_DOWN(entry.widget), static_cast<guint>(std::get<long>(value))); break;
        case Control::INTEGER:
        case Control::REAL:
        {
            const double v = entry.control.kind == Control::INTEGER ? static_cast<double>(std::get<long>(value)) : std::get<double>(value);
            gtk_adjustment_set_value(entry.number, to_slider(entry.control, v));
            break;
        }
        case Control::BUTTON: if (tell) changed(name, true); break;
        case Control::LINES:
            gtk_text_buffer_set_text(gtk_text_view_get_buffer(GTK_TEXT_VIEW(entry.lines)), std::get<std::string>(value).c_str(), -1);
            if (tell) changed(name, value);
            break;
        default:
            gtk_editable_set_text(GTK_EDITABLE(entry.widget), std::get<std::string>(value).c_str());
            if (tell) changed(name, value);
        }
        quiet = before;
    }

    // ── drawing ──

    GtkWidget* gl_area(gboolean (*render)(GtkGLArea*, GdkGLContext*, State*), void (*release)(GtkWidget*, State*))
    {
        GtkWidget* area = gtk_gl_area_new();
        gtk_widget_set_hexpand(area, TRUE);
        g_signal_connect(area, "realize", G_CALLBACK(+[](GtkGLArea* a, State* state)
        {
            gtk_gl_area_make_current(a);
            if (const GError* error = gtk_gl_area_get_error(a)) state->fail(std::string("OpenGL: ") + error->message);
        }), this);
        g_signal_connect(area, "render", G_CALLBACK(render), this);
        g_signal_connect(area, "unrealize", G_CALLBACK(release), this);
        return area;
    }

    static std::pair<int, int> pixels(GtkGLArea* area)
    {
        const int scale = gtk_widget_get_scale_factor(GTK_WIDGET(area));
        return {gtk_widget_get_width(GTK_WIDGET(area)) * scale, gtk_widget_get_height(GTK_WIDGET(area)) * scale};
    }

    static bool usable(GtkWidget* area)
    {
        gtk_gl_area_make_current(GTK_GL_AREA(area));
        return gtk_gl_area_get_error(GTK_GL_AREA(area)) == nullptr;
    }

    void set_turn(double seconds)
    {
        turn = seconds;
        last_frame = 0;
        if (turn > 0 && !tick)
            tick = gtk_widget_add_tick_callback(field_area, [](GtkWidget* area, GdkFrameClock* clock, gpointer data) -> gboolean
            {
                State& state = *static_cast<State*>(data);
                const gint64 now = gdk_frame_clock_get_frame_time(clock);
                if (state.last_frame) state.phase = std::fmod(state.phase + TURN * (now - state.last_frame) * 1e-6 / state.turn, TURN);
                state.last_frame = now;
                gtk_gl_area_queue_render(GTK_GL_AREA(area));
                return G_SOURCE_CONTINUE;
            }, this, nullptr);
        else if (!(turn > 0) && tick)
        {
            gtk_widget_remove_tick_callback(field_area, tick);
            tick = 0;
        }
    }

    void redraw_plot()
    {
        gtk_gl_area_queue_render(GTK_GL_AREA(plot_area));
        gtk_widget_queue_draw(plot_text);
    }

    // Where the frame lies depends on how wide the letters beside it are.
    void place_plot(int width, int height)
    {
        int widest = 0, line = 0, named = 0;
        for (const double t : Plot::ticks(plot.y0, plot.y1, 4))
        {
            const auto [w, h] = size_of(layout_of(plot_text, number_text(t)));
            widest = std::max(widest, w);
            line = h;
        }
        for (const Curve& curve : plot.curves) named += !curve.name.empty();
        plot.left = static_cast<float>(MARGIN + line + widest);
        plot.right = static_cast<float>(width - MARGIN);
        plot.top = static_cast<float>(named ? line + 8 : 8);
        plot.bottom = static_cast<float>(height - 2 * line - 8);
    }

    void draw_letters(cairo_t* cr, int width, int height)
    {
        if (!plot_shown) return;
        place_plot(width, height);
        GdkRGBA ink;
        gtk_widget_get_color(plot_text, &ink);
        gdk_cairo_set_source_rgba(cr, &ink);
        const auto put = [&](const Layout& layout, double x, double y)
        {
            cairo_move_to(cr, x, y);
            pango_cairo_show_layout(cr, layout.get());
        };
        for (const double t : Plot::ticks(plot.y0, plot.y1, 4))
        {
            const Layout text = layout_of(plot_text, number_text(t));
            const auto [w, h] = size_of(text);
            put(text, plot.left - 6 - w, plot.py(t) - h / 2.0);
        }
        for (const double t : Plot::ticks(plot.x0, plot.x1, 6))
        {
            const Layout text = layout_of(plot_text, number_text(t));
            const int w = size_of(text).first;
            put(text, std::clamp(plot.px(t) - w / 2.0f, 0.0f, static_cast<float>(width - w)), plot.bottom + 3);
        }
        const Layout x_label = layout_of(plot_text, options.x_label), y_label = layout_of(plot_text, options.y_label);
        const auto [xw, xh] = size_of(x_label);
        put(x_label, (plot.left + plot.right - xw) / 2, height - xh - 1);
        cairo_save(cr);
        cairo_translate(cr, 2, (plot.top + plot.bottom + size_of(y_label).first) / 2);
        cairo_rotate(cr, -TURN / 4);
        put(y_label, 0, 0);
        cairo_restore(cr);
        double at = plot.left;
        for (std::size_t i = 0; i < plot.curves.size(); i++)
        {
            if (plot.curves[i].name.empty()) continue;
            const Layout name = layout_of(plot_text, plot.curves[i].name);
            const auto [w, h] = size_of(name);
            const Color color = Plot::color(i);
            const double dash[] = {6, 3};
            cairo_save(cr);
            cairo_set_source_rgb(cr, color[0], color[1], color[2]);
            cairo_set_line_width(cr, 1.8);
            cairo_set_dash(cr, dash, Plot::dashed(i) ? 2 : 0, 0);
            cairo_move_to(cr, at, 2 + h / 2.0);
            cairo_line_to(cr, at + 22, 2 + h / 2.0);
            cairo_stroke(cr);
            cairo_restore(cr);
            put(name, at + 28, 2);
            at += 44 + w;
        }
    }

    // ── over the field ──

    // the field's own place in the area, in the area's pixels
    std::array<double, 4> field_box() const
    {
        const int w = gtk_widget_get_width(field_area), h = gtk_widget_get_height(field_area);
        const std::array<float, 4> share = field_view.place(w, h);
        return {share[0] * w, share[1] * h, share[2] * w, share[3] * h};
    }

    void point(const char* stage, double x, double y, GtkGestureDrag* drag = nullptr)
    {
        if (drag)
        {
            const GdkModifierType now = gtk_event_controller_get_current_event_state(GTK_EVENT_CONTROLLER(drag));
            held = named(GDK_KEY_VoidSymbol, now);
            held.resize(held.rfind('+') == std::string::npos ? 0 : held.rfind('+'));
        }
        if (!owner->on_point || !field_view.shown()) return;
        const auto [left, top, right, bottom] = field_box();
        const double across = (x - left) / (right - left), up = (bottom - y) / (bottom - top);
        guard([&] { owner->on_point(stage, span.x0 + std::clamp(across, 0.0, 1.0) * (span.x1 - span.x0), span.y0 + std::clamp(up, 0.0, 1.0) * (span.y1 - span.y0)); });
    }

    // where the pointer is, and what is there
    template <typename Put>
    void probe(cairo_t*, const Put& put, double line)
    {
        const auto [left, top, right, bottom] = field_box();
        const double across = (pointer_x - left) / (right - left), up = (bottom - pointer_y) / (bottom - top);
        if (pointer_x < 0 || !(across >= 0 && across < 1 && up >= 0 && up < 1)) return;
        char where[96], what[64];
        const int digits = std::clamp(static_cast<int>(std::ceil(2 - std::log10((span.x1 - span.x0) * span.per))), 0, 6);
        std::snprintf(where, sizeof where, "%.*f, %.*f %s", digits, span.per * (span.x0 + across * (span.x1 - span.x0)), digits, span.per * (span.y0 + up * (span.y1 - span.y0)), span.unit.c_str());
        const float value = field_view.value(across, up);
        std::snprintf(what, sizeof what, "%.4g %s", static_cast<double>(value), legend.unit.c_str());
        const double below = pointer_y + 16 + 2 * line < bottom ? pointer_y + 14 : pointer_y - 2 * line - 10;
        put(std::isfinite(value) ? std::string(what) : "\u2014", pointer_x + 14, below, 0);
        put(where, pointer_x + 14, below + line + 3, 0);
    }

    void draw_over(cairo_t* cr)
    {
        if (!field_view.shown()) return;
        const auto [left, top, right, bottom] = field_box();
        const double wide = right - left, tall = bottom - top;
        const auto x_of = [&](double x) { return left + (x - span.x0) / (span.x1 - span.x0) * wide; };
        const auto y_of = [&](double y) { return bottom - (y - span.y0) / (span.y1 - span.y0) * tall; };
        const auto put = [&](const std::string& text, double x, double y, double lean)     // on a light plate; lean: 0 left, 1 right of x
        {
            const Layout layout = layout_of(field_text, text);
            const auto [w, h] = size_of(layout);
            x = std::clamp(x - lean * w, left + 5, std::max(left + 5, right - w - 5));
            cairo_set_source_rgba(cr, 1, 1, 1, 0.82);
            cairo_rectangle(cr, x - 4, y - 1, w + 8, h + 2);
            cairo_fill(cr);
            cairo_set_source_rgb(cr, 0.12, 0.12, 0.13);
            cairo_move_to(cr, x, y);
            pango_cairo_show_layout(cr, layout.get());
            return std::pair<double, double>(x + w, h);
        };
        cairo_save(cr);
        cairo_rectangle(cr, left, top, wide, tall);
        cairo_clip(cr);
        cairo_set_line_cap(cr, CAIRO_LINE_CAP_ROUND);
        constexpr int DARKS = 8;                // segments as dark as each other are one path
        for (const bool halo : {true, false})   // light under the lines, so that they are seen on dark colours too
        for (int dark = 1; dark <= DARKS; dark++)
        {
            for (const Segment& s : segments)
            {
                if (std::clamp(static_cast<int>(std::lround(s[4] * DARKS)), 0, DARKS) != dark) continue;
                cairo_move_to(cr, x_of(s[0]), y_of(s[1]));
                cairo_line_to(cr, x_of(s[2]), y_of(s[3]));
            }
            const double shade = static_cast<double>(dark) / DARKS;
            cairo_set_line_width(cr, halo ? 3.0 : 1.3);
            if (halo) cairo_set_source_rgba(cr, 1, 1, 1, 0.55 * shade);
            else cairo_set_source_rgba(cr, 0.05, 0.05, 0.08, shade);
            cairo_stroke(cr);
        }
        cairo_restore(cr);

        const double line = size_of(layout_of(field_text, "0")).second;
        if (span.ruler)
        {
            cairo_set_line_width(cr, 1);
            for (const double t : Plot::ticks(span.x0 * span.per, span.x1 * span.per, 6))
            {
                const double x = std::floor(x_of(t / span.per)) + 0.5;
                cairo_set_source_rgba(cr, 0, 0, 0, 0.7);
                cairo_move_to(cr, x, bottom), cairo_line_to(cr, x, bottom - 6), cairo_stroke(cr);
                if (t > span.x0 * span.per) put(number_text(t), x, bottom - line - 9, 0.5);
            }
            for (const double t : Plot::ticks(span.y0 * span.per, span.y1 * span.per, 6))
            {
                const double y = std::floor(y_of(t / span.per)) + 0.5;
                cairo_set_source_rgba(cr, 0, 0, 0, 0.7);
                cairo_move_to(cr, left, y), cairo_line_to(cr, left + 6, y), cairo_stroke(cr);
                if (t > span.y0 * span.per && y - line / 2 > top + (legend.title.empty() ? 0 : 2.5 * line)) put(number_text(t), left + 12, y - line / 2, 0);
            }
        }
        if (span.ruler && !span.unit.empty()) put(span.unit, right - 8, bottom - 2 * line - 14, 1);
        for (const Label& one : labels)
            if (one.x > span.x0 && one.x < span.x1 && one.y > span.y0 && one.y < span.y1) put(one.text, x_of(one.x), y_of(one.y) - line / 2, 0.5);
        probe(cr, put, line);
        if (legend.title.empty()) return;
        put(legend.title + (legend.unit.empty() ? "" : "  (" + legend.unit + ")"), left + 8, top + 7, 0);
        // the bar, at the upper right: its colours from low to high, the numbers beside, the words after them
        const double length = std::min(170.0, 0.4 * tall), thick = 14, x = right - 12 - thick, y = top + 12;
        cairo_set_source_rgba(cr, 1, 1, 1, 0.82);
        cairo_rectangle(cr, x - 4, y - 4, thick + 8, length + 8);
        cairo_fill(cr);
        for (int i = 0; i < static_cast<int>(length); i++)
        {
            const std::array<float, 3> color = FieldView::shade(field_view.magnitude, 1 - static_cast<float>(i) / static_cast<float>(length));
            cairo_set_source_rgb(cr, color[0], color[1], color[2]);
            cairo_rectangle(cr, x, y + i, thick, 1.5);
            cairo_fill(cr);
        }
        const auto named = [&](double value, const std::string& word)
        {
            char text[32];
            std::snprintf(text, sizeof text, "%.3g", value);
            const std::string number = text + (legend.unit.empty() ? "" : " " + legend.unit);
            return word.empty() ? number : word + "  " + number;
        };
        const double end = field_view.end();
        put(named(end, legend.high), x - 10, y - 2, 1);
        put(named(field_view.magnitude ? end / 2 : 0, legend.middle), x - 10, y + (length - line) / 2, 1);
        put(named(field_view.magnitude ? 0 : -end, legend.low), x - 10, y + length - line + 2, 1);
    }

    void redraw_field()
    {
        gtk_gl_area_queue_render(GTK_GL_AREA(field_area));
        gtk_widget_queue_draw(field_text);
    }

    GtkWidget* build_over()
    {
        field_text = gtk_drawing_area_new();
        gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(field_text), [](GtkDrawingArea*, cairo_t* cr, int, int, gpointer data)
            { State& state = *static_cast<State*>(data); state.guard([&] { state.draw_over(cr); }); }, this, nullptr);
        GtkGesture* drag = gtk_gesture_drag_new();
        g_signal_connect(drag, "drag-begin", G_CALLBACK(+[](GtkGestureDrag* g, double x, double y, State* state) { gtk_widget_grab_focus(state->field_text); state->point("begin", x, y, g); }), this);
        const auto moved = [](GtkGestureDrag* g, double dx, double dy, State* state, const char* stage)
        {
            double x = 0, y = 0;
            if (gtk_gesture_drag_get_start_point(g, &x, &y)) state->point(stage, x + dx, y + dy, g);
        };
        static const auto go = moved;
        g_signal_connect(drag, "drag-update", G_CALLBACK(+[](GtkGestureDrag* g, double dx, double dy, State* s) { go(g, dx, dy, s, "move"); }), this);
        g_signal_connect(drag, "drag-end", G_CALLBACK(+[](GtkGestureDrag* g, double dx, double dy, State* s) { go(g, dx, dy, s, "end"); }), this);
        gtk_widget_add_controller(field_text, GTK_EVENT_CONTROLLER(drag));
        gtk_widget_set_focusable(field_text, TRUE);
        GtkEventController* keys = gtk_event_controller_key_new();
        g_signal_connect(keys, "key-pressed", G_CALLBACK(+[](GtkEventControllerKey*, guint key, guint, GdkModifierType with, State* state) -> gboolean
        {
            bool taken = false;
            if (state->owner && state->owner->on_event) state->guard([&] { taken = state->owner->on_event("key", named(key, with), 0); });
            return taken;
        }), this);
        gtk_widget_add_controller(field_text, keys);
        GtkEventController* over = gtk_event_controller_motion_new();
        g_signal_connect(over, "motion", G_CALLBACK(+[](GtkEventControllerMotion*, double x, double y, State* state)
            { state->pointer_x = x; state->pointer_y = y; gtk_widget_queue_draw(state->field_text); }), this);
        g_signal_connect(over, "leave", G_CALLBACK(+[](GtkEventControllerMotion*, State* state) { state->pointer_x = -1; gtk_widget_queue_draw(state->field_text); }), this);
        gtk_widget_add_controller(field_text, over);
        GtkWidget* overlay = gtk_overlay_new();
        gtk_overlay_set_child(GTK_OVERLAY(overlay), field_area);
        gtk_overlay_add_overlay(GTK_OVERLAY(overlay), field_text);
        return overlay;
    }

    void filed(GFile* file)
    {
        const std::unique_ptr<char, Free> path(file ? g_file_get_path(file) : nullptr);
        if (path && owner && owner->on_file) guard([&] { owner->on_file(path.get()); });
    }

    void ask_file(const std::string& title)
    {
        GtkFileDialog* dialog = gtk_file_dialog_new();
        gtk_file_dialog_set_title(dialog, title.c_str());
        gtk_file_dialog_open(dialog, GTK_WINDOW(window), nullptr, [](GObject* source, GAsyncResult* result, gpointer data)
        {
            const std::unique_ptr<std::shared_ptr<State>> state(static_cast<std::shared_ptr<State>*>(data));
            const std::unique_ptr<GFile, Unref> file(gtk_file_dialog_open_finish(GTK_FILE_DIALOG(source), result, nullptr));
            if ((*state)->window) (*state)->filed(file.get());
        }, new std::shared_ptr<State>(shared_from_this()));
        g_object_unref(dialog);
    }

    void take_files()
    {
        GtkDropTarget* drop = gtk_drop_target_new(GDK_TYPE_FILE_LIST, GDK_ACTION_COPY);
        g_signal_connect(drop, "drop", G_CALLBACK(+[](GtkDropTarget*, const GValue* value, double, double, State* state) -> gboolean
        {
            for (GSList* one = gdk_file_list_get_files(static_cast<GdkFileList*>(g_value_get_boxed(value))); one; one = one->next) state->filed(G_FILE(one->data));
            return TRUE;
        }), this);
        gtk_widget_add_controller(window, GTK_EVENT_CONTROLLER(drop));
    }

    void pick(double x)
    {
        if (!plot_shown || !owner->on_pick || !(plot.right > plot.left)) return;
        const double share = std::clamp((x - plot.left) / (plot.right - plot.left), 0.0, 1.0);
        guard([&] { owner->on_pick(plot.x0 + share * (plot.x1 - plot.x0)); });
    }

    // ── building ──

    GtkWidget* build_plot()
    {
        plot_area = gl_area(+[](GtkGLArea* area, GdkGLContext*, State* state) -> gboolean
        {
            state->guard([&]
            {
                const auto [w, h] = pixels(area);
                const int scale = gtk_widget_get_scale_factor(GTK_WIDGET(area));
                GdkRGBA ink;
                gtk_widget_get_color(state->plot_text, &ink);
                gl::load();
                if (state->plot_shown) state->place_plot(w / scale, h / scale);
                state->plot_view.draw(state->plot_shown ? state->plot : Plot(), w, h, static_cast<float>(scale), {ink.red, ink.green, ink.blue});
            });
            return TRUE;
        }, +[](GtkWidget* area, State* state) { if (usable(area)) state->plot_view.release(); });
        plot_text = gtk_drawing_area_new();
        gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(plot_text), [](GtkDrawingArea*, cairo_t* cr, int w, int h, gpointer data)
            { static_cast<State*>(data)->draw_letters(cr, w, h); }, this, nullptr);
        gtk_widget_set_cursor_from_name(plot_text, "crosshair");
        GtkGesture* drag = gtk_gesture_drag_new();
        g_signal_connect(drag, "drag-begin", G_CALLBACK(+[](GtkGestureDrag*, double x, double, State* state) { state->pick(x); }), this);
        g_signal_connect(drag, "drag-update", G_CALLBACK(+[](GtkGestureDrag* g, double dx, double, State* state)
        {
            double x = 0;
            double y = 0;
            if (gtk_gesture_drag_get_start_point(g, &x, &y)) state->pick(x + dx);
        }), this);
        gtk_widget_add_controller(plot_text, GTK_EVENT_CONTROLLER(drag));
        GtkWidget* overlay = gtk_overlay_new();
        gtk_widget_set_size_request(overlay, -1, PLOT_HEIGHT);
        gtk_overlay_set_child(GTK_OVERLAY(overlay), plot_area);
        gtk_overlay_add_overlay(GTK_OVERLAY(overlay), plot_text);
        return overlay;
    }

    // One column of settings, in their order; those marked `more` are folded away under the others, and buttons that follow each other share a row.
    struct Column { GtkWidget *box = nullptr, *folded = nullptr, *expander = nullptr, *buttons = nullptr; };

    static Column column(GtkOrientation way = GTK_ORIENTATION_VERTICAL)
    {
        Column made;
        made.box = gtk_box_new(way, 10);
        for (const auto margin : {gtk_widget_set_margin_start, gtk_widget_set_margin_end, gtk_widget_set_margin_top, gtk_widget_set_margin_bottom}) margin(made.box, MARGIN);
        return made;
    }

    void append(Column& to, const Control& control)
    {
        Entry& entry = entries[control.name];
        entry.control = control;
        entry.widget = widget_for(entry);
        entry.row = gtk_box_new(control.kind == Control::SWITCH ? GTK_ORIENTATION_HORIZONTAL : GTK_ORIENTATION_VERTICAL, 2);
        GtkWidget* label = gtk_label_new(control.label.c_str());
        gtk_label_set_xalign(GTK_LABEL(label), 0);
        gtk_label_set_wrap(GTK_LABEL(label), TRUE);
        gtk_label_set_mnemonic_widget(GTK_LABEL(label), entry.widget);
        gtk_widget_set_hexpand(label, control.group != "bar");
        if (!control.help.empty()) gtk_widget_set_tooltip_text(entry.row, control.help.c_str());
        const bool said = control.kind != Control::BUTTON && !(control.group == "bar" && control.tiles);    // else it is on the button, or plain
        if (said) gtk_box_append(GTK_BOX(entry.row), label);
        else g_object_ref_sink(label), g_object_unref(label);
        if (control.glyph)
        {
            GtkWidget* beside = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
            gtk_box_append(GTK_BOX(beside), glyph_area(entry, -1));
            gtk_widget_set_hexpand(entry.widget, TRUE);
            gtk_box_append(GTK_BOX(beside), entry.widget);
            gtk_box_append(GTK_BOX(entry.row), beside);
        }
        else gtk_box_append(GTK_BOX(entry.row), entry.widget);
        if (control.kind == Control::LINES)
        {
            GtkWidget* take = gtk_button_new_with_label(control.choices.empty() ? "Apply (Ctrl+Enter)" : control.choices[0].c_str());
            g_signal_connect(take, "clicked", G_CALLBACK(+[](GtkButton*, Entry* e) { e->state->changed(e->control.name, lines_of(*e)); }), &entry);
            gtk_box_append(GTK_BOX(entry.row), take);
        }
        if (control.more && !to.folded)
        {
            to.expander = gtk_expander_new("\u22ef");
            to.folded = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
            gtk_expander_set_child(GTK_EXPANDER(to.expander), to.folded);
        }
        GtkWidget* const box = control.more ? to.folded : to.box;
        if (control.kind != Control::BUTTON) to.buttons = nullptr;
        else if (!to.buttons)
        {
            to.buttons = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
            gtk_box_set_homogeneous(GTK_BOX(to.buttons), TRUE);
            gtk_box_append(GTK_BOX(box), to.buttons);
        }
        gtk_box_append(GTK_BOX(to.buttons ? to.buttons : box), entry.row);
    }

    static GtkWidget* scrolled(GtkWidget* child, bool rises)
    {
        GtkWidget* scroll = gtk_scrolled_window_new();
        gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(scroll), GTK_POLICY_NEVER, rises ? GTK_POLICY_AUTOMATIC : GTK_POLICY_NEVER);
        gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(scroll), child);
        gtk_widget_set_size_request(scroll, PANEL_WIDTH, -1);
        gtk_widget_set_hexpand(scroll, FALSE);      // its labels ask for width; the picture is to have it
        return scroll;
    }

    GtkWidget* build_panel()
    {
        Column all = column();
        for (const Control& control : options.controls) append(all, control);
        if (all.expander) gtk_box_append(GTK_BOX(all.box), all.expander);
        return scrolled(all.box, true);
    }

    // over the picture: what is looked at, and what is pressed often
    GtkWidget* build_bar()
    {
        GtkWidget* bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 14);
        for (const auto margin : {gtk_widget_set_margin_start, gtk_widget_set_margin_end}) margin(bar, 8);
        for (const auto margin : {gtk_widget_set_margin_top, gtk_widget_set_margin_bottom}) margin(bar, 5);
        bool any = false;
        for (const Control& control : options.controls)
        {
            if (control.group != "bar") continue;
            Column one{gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0)};
            append(one, control);
            gtk_widget_set_valign(one.box, GTK_ALIGN_CENTER);
            gtk_box_append(GTK_BOX(bar), one.box);
            any = true;
        }
        if (any) return bar;
        g_object_ref_sink(bar), g_object_unref(bar);
        return nullptr;
    }

    void choose(const std::string& name)
    {
        gtk_stack_set_visible_child_name(GTK_STACK(pages), name.c_str());
        if (const auto row = step_rows.find(name); row != step_rows.end()) gtk_list_box_select_row(GTK_LIST_BOX(steps), GTK_LIST_BOX_ROW(row->second));
    }

    GtkWidget* build_steps()
    {
        steps = gtk_list_box_new();
        gtk_list_box_set_selection_mode(GTK_LIST_BOX(steps), GTK_SELECTION_BROWSE);
        gtk_widget_add_css_class(steps, "navigation-sidebar");
        pages = gtk_stack_new();
        gtk_stack_set_vhomogeneous(GTK_STACK(pages), FALSE);
        gtk_widget_set_vexpand(pages, TRUE);
        for (const Group& group : options.groups)
        {
            GtkWidget *row = gtk_box_new(GTK_ORIENTATION_VERTICAL, 1), *title = gtk_label_new(nullptr), *summary = gtk_label_new("");
            const std::unique_ptr<char, Free> bold(g_markup_printf_escaped("<b>%s</b>", group.title.c_str()));
            gtk_label_set_markup(GTK_LABEL(title), bold.get());
            for (GtkWidget* label : {title, summary}) gtk_label_set_xalign(GTK_LABEL(label), 0), gtk_box_append(GTK_BOX(row), label);
            gtk_label_set_ellipsize(GTK_LABEL(summary), PANGO_ELLIPSIZE_END);
            gtk_widget_add_css_class(summary, "dim-label");
            gtk_widget_add_css_class(summary, "caption");
            GtkWidget* item = gtk_list_box_row_new();
            gtk_list_box_row_set_child(GTK_LIST_BOX_ROW(item), row);
            g_object_set_data_full(G_OBJECT(item), "step", g_strdup(group.name.c_str()), g_free);
            gtk_list_box_append(GTK_LIST_BOX(steps), item);
            summaries[group.name] = summary;
            step_rows[group.name] = item;

            Column page = column();
            if (!group.text.empty())
            {
                GtkWidget* text = gtk_label_new(group.text.c_str());
                gtk_label_set_xalign(GTK_LABEL(text), 0);
                gtk_label_set_wrap(GTK_LABEL(text), TRUE);
                gtk_label_set_max_width_chars(GTK_LABEL(text), 34);
                gtk_widget_add_css_class(text, "dim-label");
                gtk_box_append(GTK_BOX(page.box), text);
            }
            for (const Control& control : options.controls)
                if (control.group == group.name || (&group == &options.groups.back() && control.group != "bar" && !known(control.group))) append(page, control);
            if (page.expander) gtk_box_append(GTK_BOX(page.box), page.expander);
            gtk_stack_add_named(GTK_STACK(pages), page.box, group.name.c_str());
        }
        g_signal_connect(steps, "row-selected", G_CALLBACK(+[](GtkListBox*, GtkListBoxRow* row, State* state)
        {
            if (row) gtk_stack_set_visible_child_name(GTK_STACK(state->pages), static_cast<const char*>(g_object_get_data(G_OBJECT(row), "step")));
        }), this);
        gtk_list_box_select_row(GTK_LIST_BOX(steps), gtk_list_box_get_row_at_index(GTK_LIST_BOX(steps), 0));
        GtkWidget *panel = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0), *under = scrolled(pages, true);
        gtk_widget_set_vexpand(under, TRUE);
        for (GtkWidget* one : {scrolled(steps, false), gtk_separator_new(GTK_ORIENTATION_HORIZONTAL), under}) gtk_box_append(GTK_BOX(panel), one);
        return panel;
    }

    bool known(const std::string& group) const
    {
        return std::any_of(options.groups.begin(), options.groups.end(), [&](const Group& g) { return g.name == group; });
    }

    void build()
    {
        GtkCssProvider* style = gtk_css_provider_new();
        gtk_css_provider_load_from_data(style, "button.m00nny-tile { padding: 3px 1px; }", -1);      // load_from_string is of GTK 4.12
        gtk_style_context_add_provider_for_display(gdk_display_get_default(), GTK_STYLE_PROVIDER(style), GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
        g_object_unref(style);
        window = gtk_window_new();
        gtk_window_set_title(GTK_WINDOW(window), options.title.c_str());
        gtk_window_set_default_size(GTK_WINDOW(window), options.width, options.height);
        g_signal_connect(window, "close-request", G_CALLBACK(+[](GtkWindow*, State* state) -> gboolean
        {
            if (state->loop) g_main_loop_quit(state->loop);
            return TRUE;            // `run` takes it down
        }), this);

        field_area = gl_area(+[](GtkGLArea* area, GdkGLContext*, State* state) -> gboolean
        {
            state->guard([&]
            {
                const auto [w, h] = pixels(area);
                gl::load();
                state->field_view.draw(w, h, static_cast<float>(state->phase));
            });
            return TRUE;
        }, +[](GtkWidget* area, State* state) { if (usable(area)) state->field_view.release(); });
        gtk_widget_set_vexpand(field_area, TRUE);

        status_label = gtk_label_new("");
        gtk_label_set_xalign(GTK_LABEL(status_label), 0);
        gtk_label_set_wrap(GTK_LABEL(status_label), TRUE);
        gtk_widget_set_margin_start(status_label, 12);
        gtk_widget_set_margin_end(status_label, 12);
        gtk_widget_set_margin_top(status_label, 6);
        gtk_widget_set_margin_bottom(status_label, 8);

        GtkWidget* shown = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
        if (!options.groups.empty())
            if (GtkWidget* bar = build_bar()) gtk_box_append(GTK_BOX(shown), bar);
        for (GtkWidget* widget : {build_over(), build_plot(), status_label}) gtk_box_append(GTK_BOX(shown), widget);
        GtkWidget* row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0);
        if (!options.groups.empty())
        {
            GtkWidget* sides = gtk_paned_new(GTK_ORIENTATION_HORIZONTAL);       // what is between them can be drawn aside
            gtk_paned_set_start_child(GTK_PANED(sides), build_steps());
            gtk_paned_set_end_child(GTK_PANED(sides), shown);
            gtk_paned_set_resize_start_child(GTK_PANED(sides), FALSE);
            gtk_paned_set_shrink_start_child(GTK_PANED(sides), FALSE);
            gtk_paned_set_shrink_end_child(GTK_PANED(sides), FALSE);
            if (options.panel > 0) gtk_paned_set_position(GTK_PANED(sides), options.panel);
            gtk_widget_set_hexpand(sides, TRUE);
            gtk_box_append(GTK_BOX(row), sides);
        }
        else gtk_box_append(GTK_BOX(row), shown);
        if (options.groups.empty() && !options.controls.empty())
        {
            gtk_box_append(GTK_BOX(row), gtk_separator_new(GTK_ORIENTATION_VERTICAL));
            gtk_box_append(GTK_BOX(row), build_panel());
        }
        gtk_window_set_child(GTK_WINDOW(window), row);
        take_files();
    }

    void take_down()
    {
        if (!window) return;
        if (settle) g_source_remove(settle);
        settle = 0;
        set_turn(0);
        gtk_window_destroy(GTK_WINDOW(window));
        window = field_area = field_text = plot_area = plot_text = status_label = steps = pages = nullptr;
        entries.clear(), summaries.clear(), step_rows.clear();
    }

    void stop_workers()
    {
        std::map<std::string, std::shared_ptr<Worker>> all;
        {
            std::lock_guard<std::mutex> lock(workers_mutex);
            closed = true;
            all = workers;
        }
        for (const auto& [name, worker] : all) worker->stop();
    }

    void save(const std::string& path)
    {
        const std::unique_ptr<GdkPaintable, Unref> paintable(gtk_widget_paintable_new(window));
        GtkSnapshot* snapshot = gtk_snapshot_new();
        gdk_paintable_snapshot(paintable.get(), GDK_SNAPSHOT(snapshot), gtk_widget_get_width(window), gtk_widget_get_height(window));
        GskRenderNode* node = gtk_snapshot_free_to_node(snapshot);
        if (!node) throw std::runtime_error("the window has not been drawn yet");
        const std::unique_ptr<GdkTexture, Unref> texture(gsk_renderer_render_texture(gtk_native_get_renderer(GTK_NATIVE(window)), node, nullptr));
        gsk_render_node_unref(node);
        if (!gdk_texture_save_to_png(texture.get(), path.c_str())) throw std::runtime_error("cannot write " + path);
    }
};

Window::Window(WindowOptions options) : state(std::make_shared<State>())
{
    if (!gtk_init_check()) throw std::runtime_error("there is no display to open a window on");
    std::setlocale(LC_NUMERIC, "C");        // GTK took the user's locale: numbers are written with a point all the same
    state->owner = this;
    state->options = std::move(options);
    state->build();
}

Window::~Window()
{
    state->stop_workers();
    state->take_down();
    state->owner = nullptr;
}

void Window::run()
{
    if (!state->window) throw std::runtime_error("the window has been closed");
    state->loop = g_main_loop_new(nullptr, FALSE);
    const guint beat = g_timeout_add(BEAT, [](gpointer data) -> gboolean
    {
        State& state = *static_cast<State*>(data);
        bool on = true;
        if (state.owner->on_beat) state.guard([&] { on = state.owner->on_beat(); });
        if (!on) g_main_loop_quit(state.loop);
        return G_SOURCE_CONTINUE;
    }, state.get());
    gtk_window_present(GTK_WINDOW(state->window));
    g_main_loop_run(state->loop);
    g_source_remove(beat);
    gtk_widget_set_visible(state->window, FALSE);
    while (g_main_context_iteration(nullptr, FALSE)) {}     // it goes at once; what still works beside it is waited for after
    state->stop_workers();
    state->take_down();
    g_main_loop_unref(std::exchange(state->loop, nullptr));
}

void Window::quit() { state->post([](State& s) { if (s.loop) g_main_loop_quit(s.loop); }); }

void Window::field(std::shared_ptr<const FieldImage> image)
{
    state->post([image = std::move(image)](State& s) { s.field_view.set(image); s.redraw_field(); });
}

void Window::magnitude(bool on)
{
    state->post([on](State& s) { s.field_view.magnitude = on; s.redraw_field(); });
}

void Window::scale(double value) { state->post([value](State& s) { s.field_view.scale = static_cast<float>(value); s.redraw_field(); }); }
void Window::legend(Legend legend) { state->post([legend = std::move(legend)](State& s) { s.legend = legend; gtk_widget_queue_draw(s.field_text); }); }
void Window::span(Span span) { state->post([span](State& s) { s.span = span; gtk_widget_queue_draw(s.field_text); }); }

void Window::segments(std::vector<Segment> segments)
{
    state->post([segments = std::move(segments)](State& s) { s.segments = segments; gtk_widget_queue_draw(s.field_text); });
}

void Window::labels(std::vector<Label> labels)
{
    state->post([labels = std::move(labels)](State& s) { s.labels = labels; gtk_widget_queue_draw(s.field_text); });
}

void Window::mark(const std::string& name, long first, long last)
{
    state->post([name, first, last](State& s)
    {
        const auto found = s.entries.find(name);
        if (found != s.entries.end() && found->second.lines) State::mark(GTK_TEXT_VIEW(found->second.lines), first, last);
    });
}

std::string Window::text(const std::string& name) const
{
    const auto found = state->entries.find(name);
    return found == state->entries.end() || !found->second.lines ? std::string() : State::lines_of(found->second);
}

std::string Window::held() const { return state->held; }

void Window::glyph(const std::string& name, int choice, std::vector<Stroke> strokes)
{
    state->post([name, choice, strokes = std::move(strokes)](State& s) { s.glyph(name, choice, strokes); });
}

void Window::ask_file(std::string title) { state->post([title = std::move(title)](State& s) { s.ask_file(title); }); }

void Window::turning(double seconds) { state->post([seconds](State& s) { s.set_turn(seconds); }); }

void Window::curves(std::vector<Curve> curves)
{
    state->post([curves = std::move(curves)](State& s) { s.plot.curves = curves; s.plot_shown = s.plot.measure(); s.redraw_plot(); });
}

void Window::marker(std::optional<double> x) { state->post([x](State& s) { s.plot.marker = x; s.redraw_plot(); }); }

void Window::status(std::string text)
{
    state->post([text = std::move(text)](State& s)
    {
        {
            std::lock_guard<std::mutex> lock(s.text_mutex);
            s.status_text = text;
        }
        s.show_text();
    });
}

void Window::set(const std::string& name, Value value, bool tell)
{
    state->post([name, value = std::move(value), tell](State& s) { s.set(name, value, tell); });
}

void Window::show_only(std::vector<std::string> names)
{
    state->post([names = std::move(names)](State& s)
    {
        for (const auto& [name, entry] : s.entries)
            gtk_widget_set_visible(entry.row, std::find(names.begin(), names.end(), name) != names.end());
    });
}

void Window::summary(const std::string& group, std::string text)
{
    state->post([group, text = std::move(text)](State& s)
    {
        const auto found = s.summaries.find(group);
        if (found == s.summaries.end()) return;
        gtk_label_set_text(GTK_LABEL(found->second), text.c_str());
        gtk_widget_set_tooltip_text(found->second, text.c_str());
    });
}

void Window::axes(std::string x_label, std::string y_label)
{
    state->post([x_label = std::move(x_label), y_label = std::move(y_label)](State& s) { s.options.x_label = x_label, s.options.y_label = y_label; s.redraw_plot(); });
}

void Window::step(const std::string& group) { state->post([group](State& s) { if (s.pages) s.choose(group); }); }

void Window::save(std::string path) { state->post([path = std::move(path)](State& s) { s.save(path); }); }

void Window::submit(const std::string& worker, std::function<void()> work)
{
    std::shared_ptr<Worker> one;
    {
        std::lock_guard<std::mutex> lock(state->workers_mutex);
        if (state->closed) return;
        std::shared_ptr<Worker>& found = state->workers[worker];
        if (!found) found = std::make_shared<Worker>();
        one = found;
    }
    one->submit(std::move(work));
}

std::string Window::status() const { std::lock_guard<std::mutex> lock(state->text_mutex); return state->status_text; }
std::string Window::trouble() const { std::lock_guard<std::mutex> lock(state->text_mutex); return state->trouble_text; }

} // namespace m00nny::gui

#else // no GTK in this build

namespace m00nny::gui {

struct Window::State {};

Window::Window(WindowOptions)
{
    throw std::runtime_error("this was built without GTK 4: install its development package (libgtk-4-dev, gtk4-devel, "
                             "or `brew install gtk4`) and start again");
}
Window::~Window() = default;
void Window::run() {}
void Window::quit() {}
void Window::field(std::shared_ptr<const FieldImage>) {}
void Window::magnitude(bool) {}
void Window::scale(double) {}
void Window::legend(Legend) {}
void Window::span(Span) {}
void Window::segments(std::vector<Segment>) {}
void Window::labels(std::vector<Label>) {}
void Window::glyph(const std::string&, int, std::vector<Stroke>) {}
void Window::ask_file(std::string) {}
void Window::mark(const std::string&, long, long) {}
std::string Window::text(const std::string&) const { return {}; }
std::string Window::held() const { return {}; }
void Window::turning(double) {}
void Window::curves(std::vector<Curve>) {}
void Window::marker(std::optional<double>) {}
void Window::status(std::string) {}
void Window::set(const std::string&, Value, bool) {}
void Window::show_only(std::vector<std::string>) {}
void Window::summary(const std::string&, std::string) {}
void Window::axes(std::string, std::string) {}
void Window::step(const std::string&) {}
void Window::save(std::string) {}
void Window::submit(const std::string&, std::function<void()>) {}
std::string Window::status() const { return {}; }
std::string Window::trouble() const { return {}; }

} // namespace m00nny::gui

#endif

bool m00nny::gui::Window::cancelled() { return m00nny::gui::Worker::current().cancelled(); }
