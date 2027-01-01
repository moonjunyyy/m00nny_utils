#include "window.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>

#include "desk.h"
#include "dock.h"
#include "outline.h"
#include "editor.h"
#include "platform.h"
#include "theme.h"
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
        GtkWidget *row = nullptr, *widget = nullptr;
        std::unique_ptr<Editor> lines;
        GtkAdjustment* number = nullptr;
        std::map<int, std::vector<Stroke>> glyphs;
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
    Editor* script = nullptr;                               // the first text of several lines
    std::unique_ptr<Dock> dock;
    std::unique_ptr<Outline> outline, pages_of_sheet;
    GtkWidget* sheet_window = nullptr;
    std::unique_ptr<Log> log;
    Menus menus;
    GtkWidget *tool_row = nullptr, *action_row = nullptr;
    GtkCssProvider* style = nullptr;
    std::vector<GtkWidget*> names;                          // under the glyphs of tiles and buttons
    std::map<std::string, std::vector<Stroke>> tool_glyphs;
    bool worded = true;
    double letters = 10;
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
    std::map<std::string, std::pair<int, std::string>> on_way;      // texts of files that are given and not in the window yet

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

    // Text for a file: from now on it is what the file holds, for whoever reads it, though the window has it a moment later.
    void deliver(const std::string& key, const std::string& text, std::function<void(State&)> act)
    {
        {
            std::lock_guard<std::mutex> lock(text_mutex);
            auto& one = on_way[key];
            one.first++, one.second = text;
        }
        const std::shared_ptr<void> done(nullptr, [state = weak_from_this(), key](void*)     // when it is there, and when it is given up
        {
            const auto self = state.lock();
            if (!self) return;
            std::lock_guard<std::mutex> lock(self->text_mutex);
            if (const auto one = self->on_way.find(key); one != self->on_way.end() && !--one->second.first) self->on_way.erase(one);
        });
        post([act = std::move(act), done](State& s) { act(s); });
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

    static void draw_strokes(GtkWidget* a, cairo_t* cr, int w, int h, const std::vector<Stroke>& all)
    {
        GdkRGBA ink;
        gtk_widget_get_color(a, &ink);
        cairo_set_line_cap(cr, CAIRO_LINE_CAP_ROUND);
        cairo_set_line_join(cr, CAIRO_LINE_JOIN_ROUND);
        for (const Stroke& stroke : all)
        {
            for (std::size_t i = 0; i + 1 < stroke.points.size(); i += 2) cairo_line_to(cr, stroke.points[i] * w, (1 - stroke.points[i + 1]) * h);
            const double lift = theme().dark ? 0.35 : 0;        // a colour that was chosen for light ground
            if (stroke.color) cairo_set_source_rgb(cr, (*stroke.color)[0] + lift * (1 - (*stroke.color)[0]), (*stroke.color)[1] + lift * (1 - (*stroke.color)[1]), (*stroke.color)[2] + lift * (1 - (*stroke.color)[2]));
            else gdk_cairo_set_source_rgba(cr, &ink);
            cairo_set_line_width(cr, stroke.width);
            if (stroke.fill) cairo_fill(cr);
            else cairo_stroke(cr);
        }
    }

    GtkWidget* glyph_area(Entry& entry, int choice)
    {
        GtkWidget* area = gtk_drawing_area_new();
        const int size = options.desk ? 24 : GLYPH;
        gtk_drawing_area_set_content_width(GTK_DRAWING_AREA(area), size);
        gtk_drawing_area_set_content_height(GTK_DRAWING_AREA(area), size);
        gtk_widget_set_halign(area, GTK_ALIGN_CENTER);
        gtk_widget_set_valign(area, GTK_ALIGN_CENTER);
        g_object_set_data(G_OBJECT(area), "choice", GINT_TO_POINTER(choice));
        gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(area), [](GtkDrawingArea* a, cairo_t* cr, int w, int h, gpointer data)
        {
            const Entry& e = *static_cast<Entry*>(data);
            const auto found = e.glyphs.find(GPOINTER_TO_INT(g_object_get_data(G_OBJECT(a), "choice")));
            if (found == e.glyphs.end()) return;
            draw_strokes(GTK_WIDGET(a), cr, w, h, found->second);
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

    GtkWidget* tile_for(Entry& entry, int i)
    {
        GtkWidget *tile = gtk_toggle_button_new(), *inside = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0), *name = gtk_label_new(nullptr);
        const std::unique_ptr<char, Free> small(g_markup_printf_escaped("<small>%s</small>", entry.control.choices[i].c_str()));
        gtk_label_set_markup(GTK_LABEL(name), small.get());
        gtk_box_append(GTK_BOX(inside), glyph_area(entry, i));
        gtk_box_append(GTK_BOX(inside), name);
        gtk_widget_set_visible(name, worded);
        names.push_back(name);
        gtk_widget_set_tooltip_text(tile, entry.control.choices[i].c_str());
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
        return tile;
    }

    GtkWidget* tiles_for(Entry& entry)
    {
        if (options.desk && (entry.control.group == "bar" || entry.control.group == "tools"))
        {
            GtkWidget* flow = gtk_flow_box_new();       // as many beside each other as there is room for
            gtk_flow_box_set_selection_mode(GTK_FLOW_BOX(flow), GTK_SELECTION_NONE);
            gtk_flow_box_set_homogeneous(GTK_FLOW_BOX(flow), TRUE);
            gtk_flow_box_set_max_children_per_line(GTK_FLOW_BOX(flow), entry.control.group == "bar" ? 30 : 1);
            gtk_flow_box_set_min_children_per_line(GTK_FLOW_BOX(flow), 1);
            for (std::size_t i = 0; i < entry.control.choices.size(); i++)
            {
                GtkWidget* tile = tile_for(entry, static_cast<int>(i));
                gtk_flow_box_append(GTK_FLOW_BOX(flow), tile);
                gtk_widget_set_focusable(gtk_widget_get_parent(tile), FALSE);
            }
            return flow;
        }
        GtkWidget* grid = gtk_grid_new();
        gtk_grid_set_column_homogeneous(GTK_GRID(grid), TRUE);
        gtk_grid_set_column_spacing(GTK_GRID(grid), 4);
        gtk_grid_set_row_spacing(GTK_GRID(grid), 4);
        const int count = static_cast<int>(entry.control.choices.size()), across = count <= MOST_IN_ROW || entry.control.group == "bar" ? count : TILES_IN_ROW;
        for (int i = 0; i < count; i++)
        {
            GtkWidget* tile = tile_for(entry, i);
            gtk_grid_attach(GTK_GRID(grid), tile, i % across, i / across, 1, 1);
        }
        return grid;
    }

    // a slider by factors runs over the logarithm of its value
    static double to_slider(const Control& c, double value) { return c.log ? std::log10(value) : value; }

    static std::string named(guint key, GdkModifierType held)
    {
        const char* name = gdk_keyval_name(gdk_keyval_to_lower(key));
        std::string all;
        if (commands(held)) all += "ctrl+";
        if (held & GDK_SHIFT_MASK) all += "shift+";
        if (held & GDK_ALT_MASK) all += "alt+";
        return all + (name ? name : "");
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
            entry.lines = std::make_unique<Editor>(std::get<std::string>(c.value));
            if (!script) script = entry.lines.get();
            entry.lines->take = [e = &entry] { e->state->take(*e); };
            entry.lines->tell = [this, e = &entry](const std::string& kind, const std::string& key, long number)
            {
                bool cared = false;
                if (owner && owner->on_event) guard([&] { cared = owner->on_event(kind, key, number); });
                return cared;
            };
            return entry.lines->widget();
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

    // what is written is to count now: a program with files knows which one that is about
    void take(Entry& entry)
    {
        bool cared = false;
        if (owner && owner->on_event) guard([&] { cared = owner->on_event("run", entry.lines->shown(), 0); });
        if (!cared) changed(entry.control.name, entry.lines->read(entry.lines->main()));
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
            entry.lines->write(entry.lines->main(), std::get<std::string>(value));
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
        const std::array<double, 3> plate = theme().plate(), ink = theme().ink();
        const auto x_of = [&](double x) { return left + (x - span.x0) / (span.x1 - span.x0) * wide; };
        const auto y_of = [&](double y) { return bottom - (y - span.y0) / (span.y1 - span.y0) * tall; };
        const auto put = [&](const std::string& text, double x, double y, double lean)     // on a light plate; lean: 0 left, 1 right of x
        {
            const Layout layout = layout_of(field_text, text);
            const auto [w, h] = size_of(layout);
            x = std::clamp(x - lean * w, left + 5, std::max(left + 5, right - w - 5));
            cairo_set_source_rgba(cr, plate[0], plate[1], plate[2], 0.82);
            cairo_rectangle(cr, x - 4, y - 1, w + 8, h + 2);
            cairo_fill(cr);
            cairo_set_source_rgb(cr, ink[0], ink[1], ink[2]);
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
            if (halo) cairo_set_source_rgba(cr, plate[0], plate[1], plate[2], 0.55 * shade);
            else cairo_set_source_rgba(cr, ink[0], ink[1], ink[2], theme().dark ? 0.75 * shade : shade);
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
                cairo_set_source_rgba(cr, ink[0], ink[1], ink[2], 0.7);
                cairo_move_to(cr, x, bottom), cairo_line_to(cr, x, bottom - 6), cairo_stroke(cr);
                if (t > span.x0 * span.per) put(number_text(t), x, bottom - line - 9, 0.5);
            }
            for (const double t : Plot::ticks(span.y0 * span.per, span.y1 * span.per, 6))
            {
                const double y = std::floor(y_of(t / span.per)) + 0.5;
                cairo_set_source_rgba(cr, ink[0], ink[1], ink[2], 0.7);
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
        cairo_set_source_rgba(cr, plate[0], plate[1], plate[2], 0.82);
        cairo_rectangle(cr, x - 4, y - 4, thick + 8, length + 8);
        cairo_fill(cr);
        for (int i = 0; i < static_cast<int>(length); i++)
        {
            const std::array<float, 3> color = field_view.shade(1 - static_cast<float>(i) / static_cast<float>(length));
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
        g_signal_connect(keys, "key-pressed", G_CALLBACK(+[](GtkEventControllerKey*, guint key, guint code, GdkModifierType with, State* state) -> gboolean
        {
            bool taken = false;
            if (state->owner && state->owner->on_event) state->guard([&] { taken = state->owner->on_event("key", named(latin(key, code), with), 0); });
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

    // where GTK cannot open its own dialog: the path, written by hand
    void ask_typed(const std::string& title, const std::string& start, std::function<void(State&, const std::string&)> then)
    {
        struct Asked { std::shared_ptr<State> state; std::function<void(State&, const std::string&)> then; GtkWidget *window, *entry; };
        GtkWidget *made = gtk_window_new(), *entry = gtk_entry_new(), *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
        gtk_window_set_title(GTK_WINDOW(made), title.c_str());
        gtk_window_set_transient_for(GTK_WINDOW(made), GTK_WINDOW(window));
        gtk_window_set_modal(GTK_WINDOW(made), TRUE);
        gtk_window_set_default_size(GTK_WINDOW(made), 560, -1);
        round(box, 12, 12);
        gtk_editable_set_text(GTK_EDITABLE(entry), start.empty() ? (std::string(g_get_home_dir()) + "/").c_str() : start.c_str());
        gtk_box_append(GTK_BOX(box), gtk_label_new(title.c_str()));
        gtk_box_append(GTK_BOX(box), entry);
        GtkWidget* go = gtk_button_new_with_label("OK");
        gtk_widget_set_halign(go, GTK_ALIGN_END);
        gtk_box_append(GTK_BOX(box), go);
        gtk_window_set_child(GTK_WINDOW(made), box);
        auto* asked = new Asked{shared_from_this(), std::move(then), made, entry};
        g_object_set_data_full(G_OBJECT(made), "asked", asked, [](gpointer p) { delete static_cast<Asked*>(p); });
        const auto taken = +[](GtkWidget*, Asked* a)
        {
            const std::string path = gtk_editable_get_text(GTK_EDITABLE(a->entry));
            const std::shared_ptr<State> state = a->state;
            const auto act = a->then;
            gtk_window_destroy(GTK_WINDOW(a->window));
            if (!path.empty() && state->window) act(*state, path);
        };
        g_signal_connect(entry, "activate", G_CALLBACK(taken), asked);
        g_signal_connect(go, "clicked", G_CALLBACK(taken), asked);
        GtkEventController* keys = gtk_event_controller_key_new();
        g_signal_connect(keys, "key-pressed", G_CALLBACK(+[](GtkEventControllerKey* k, guint key, guint, GdkModifierType, gpointer) -> gboolean
        {
            if (key != GDK_KEY_Escape) return FALSE;
            gtk_window_destroy(GTK_WINDOW(gtk_widget_get_root(gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(k)))));
            return TRUE;
        }), nullptr);
        gtk_event_controller_set_propagation_phase(keys, GTK_PHASE_CAPTURE);
        gtk_widget_add_controller(made, keys);
        gtk_window_present(GTK_WINDOW(made));
        gtk_widget_grab_focus(entry);
    }

    void ask_file(const std::string& title)
    {
        if (!has_file_dialogs()) return ask_typed(title, "", [](State& s, const std::string& path)
        {
            const std::unique_ptr<GFile, Unref> file(g_file_new_for_path(path.c_str()));
            s.filed(file.get());
        });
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
        if (control.kind == Control::LINES && !options.desk)
        {
            GtkWidget* take = gtk_button_new_with_label(control.choices.empty() ? "Apply (Ctrl+Enter)" : control.choices[0].c_str());
            g_signal_connect(take, "clicked", G_CALLBACK(+[](GtkButton*, Entry* e) { e->state->take(*e); }), &entry);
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
        for (const Control& control : options.controls) if (!elsewhere(control)) append(all, control);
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
            if (options.desk && std::none_of(options.controls.begin(), options.controls.end(), [&](const Control& c) { return !elsewhere(c) && (c.group == group.name || (&group == &options.groups.back() && !known(c.group))); }) && group.text.empty()) continue;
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
                if (!elsewhere(control) && (control.group == group.name || (&group == &options.groups.back() && control.group != "bar" && !known(control.group)))) append(page, control);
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

    // on a desk these have a place of their own
    bool elsewhere(const Control& c) const { return options.desk && (c.kind == Control::LINES || c.group == "bar" || c.group == "tools" || c.group == "hidden"); }

    static void round(GtkWidget* box, int across, int down)
    {
        for (const auto margin : {gtk_widget_set_margin_start, gtk_widget_set_margin_end}) margin(box, across);
        for (const auto margin : {gtk_widget_set_margin_top, gtk_widget_set_margin_bottom}) margin(box, down);
    }

    // over everything the menus and the buttons, below a line of status, between them the panes
    void build_desk(GtkWidget* over, GtkWidget* plot)
    {
        GtkWidget *all = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0), *hidden = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
        menus.bar = gtk_popover_menu_bar_new_from_model(nullptr);
        menus.chosen = [this](const std::string& id) { if (owner && owner->on_event) guard([&] { owner->on_event("menu", id, 0); }); };
        GtkWidget *row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6), *controls = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 2);
        tool_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 2);
        gtk_box_append(GTK_BOX(row), tool_row);
        gtk_box_append(GTK_BOX(row), controls);
        gtk_widget_add_css_class(row, "m00nny-tools");
        dock = std::make_unique<Dock>();
        dock->opened = [this](GtkWidget* one) { menus.listen(one); };
        menus.listen(window);
        GtkWidget *picture = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0), *looks = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0), *beside = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0), *hand = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
        action_row = gtk_flow_box_new();
        gtk_flow_box_set_selection_mode(GTK_FLOW_BOX(action_row), GTK_SELECTION_NONE);
        gtk_flow_box_set_max_children_per_line(GTK_FLOW_BOX(action_row), 12);
        gtk_widget_set_visible(action_row, FALSE);
        gtk_widget_set_halign(action_row, GTK_ALIGN_START);
        for (const Control& control : options.controls)
        {
            if (control.kind != Control::LINES && control.group != "bar" && control.group != "tools" && control.group != "hidden") continue;
            Column one{gtk_box_new(GTK_ORIENTATION_VERTICAL, 0)};
            append(one, control);
            GtkWidget* to = control.group == "hidden" ? hidden : control.group == "tools" ? hand : control.kind == Control::BUTTON ? controls : looks;
            if (control.kind == Control::LINES)
            {
                gtk_widget_set_vexpand(one.box, TRUE);
                Entry& entry = entries.at(control.name);
                if (GtkWidget* label = gtk_widget_get_first_child(entry.row); GTK_IS_LABEL(label)) gtk_widget_set_visible(label, FALSE);
                if (entry.lines.get() == script) dock->add("script", pane_name("script"), one.box, options.outline ? "right" : "left");
                else gtk_box_append(GTK_BOX(hidden), one.box);
                continue;
            }
            if (control.kind != Control::BUTTON) if (GtkWidget* label = gtk_widget_get_first_child(entries.at(control.name).row); GTK_IS_LABEL(label)) gtk_widget_set_visible(label, FALSE);
            gtk_box_append(GTK_BOX(to), one.box);
        }
        gtk_widget_set_visible(hidden, FALSE);
        const bool settings = std::any_of(options.controls.begin(), options.controls.end(), [&](const Control& c) { return !elsewhere(c); });
        if (options.outline)
        {
            outline = std::make_unique<Outline>();
            outline->told = [this](const std::string& kind, const std::string& what) { if (owner && owner->on_event) guard([&] { owner->on_event(kind, what, 0); }); };
            dock->add("model", pane_name("model"), outline->tree, "left");
            dock->add("settings", pane_name("settings"), outline->settings, "left");
        }
        else if (settings) dock->add("settings", pane_name("settings"), options.groups.empty() ? build_panel() : build_steps(), "left");
        gtk_widget_set_vexpand(over, TRUE), gtk_widget_set_hexpand(over, TRUE);
        gtk_widget_set_size_request(over, 220, 160);
        gtk_widget_add_css_class(hand, "m00nny-hand");
        for (GtkWidget* w : {hand, over}) gtk_box_append(GTK_BOX(beside), w);
        for (GtkWidget* w : {looks, action_row, beside}) gtk_box_append(GTK_BOX(picture), w);
        dock->add("picture", pane_name("picture"), picture, "middle");
        dock->add("curves", pane_name("curves"), plot, "below");
        if (options.outline)
        {
            log = std::make_unique<Log>();
            dock->add("log", pane_name("log"), log->widget, "below");
        }
        std::map<std::string, std::string> words;
        for (const auto& [name, word] : options.panes) words[name] = word;
        dock->owner(GTK_WINDOW(window), words);
        dock->usual(options.outline ? "H0.21(V0.50(model,settings),H0.64(V0.74(picture,curves+log),script))" : "H0.42(script+settings,V0.72(picture,curves))");
        dock->arrange("#tree=first");
        dock->changed = [this] { if (owner && owner->on_event) guard([&] { owner->on_event("layout", "", 0); }); };
        gtk_box_append(GTK_BOX(all), menus.bar);
        for (GtkWidget* w : {row, gtk_separator_new(GTK_ORIENTATION_HORIZONTAL), dock->widget(), gtk_separator_new(GTK_ORIENTATION_HORIZONTAL), status_label, hidden}) gtk_box_append(GTK_BOX(all), w);
        gtk_window_set_child(GTK_WINDOW(window), all);
        GtkEventController* keys = gtk_event_controller_key_new();          // what nothing else took
        gtk_event_controller_set_propagation_phase(keys, GTK_PHASE_BUBBLE);
        g_signal_connect(keys, "key-pressed", G_CALLBACK(+[](GtkEventControllerKey*, guint key, guint code, GdkModifierType with, State* state) -> gboolean
        {
            GtkWidget* focus = gtk_window_get_focus(GTK_WINDOW(state->window));
            if (focus && (GTK_IS_EDITABLE(focus) || GTK_IS_TEXT(focus) || GTK_IS_TEXT_VIEW(focus))) return FALSE;
            bool taken = false;
            if (state->owner && state->owner->on_event) state->guard([&] { taken = state->owner->on_event("key", named(latin(key, code), with), 1); });
            return taken;
        }), this);
        gtk_widget_add_controller(window, keys);
    }

    std::string pane_name(const std::string& name) const
    {
        for (const auto& [one, word] : options.panes) if (one == name) return word;
        return name;
    }

    void sheet(const std::string& title, const std::vector<Node>& all, const std::string& chosen, const std::string& head, const std::string& text, const std::vector<Setting>& form, bool open)
    {
        if (!sheet_window)
        {
            if (!open) return;
            pages_of_sheet = std::make_unique<Outline>();
            pages_of_sheet->told = [this](const std::string& kind, const std::string& what) { if (owner && owner->on_event) guard([&] { owner->on_event("sheet " + kind, what, 0); }); };
            sheet_window = gtk_window_new();
            gtk_window_set_transient_for(GTK_WINDOW(sheet_window), GTK_WINDOW(window));
            gtk_window_set_hide_on_close(GTK_WINDOW(sheet_window), TRUE);
            gtk_window_set_default_size(GTK_WINDOW(sheet_window), 620, 380);
            GtkWidget* both = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0);
            gtk_widget_set_size_request(pages_of_sheet->tree, 170, -1);
            gtk_widget_set_hexpand(pages_of_sheet->settings, TRUE);
            for (GtkWidget* w : {pages_of_sheet->tree, gtk_separator_new(GTK_ORIENTATION_VERTICAL), pages_of_sheet->settings}) gtk_box_append(GTK_BOX(both), w);
            gtk_window_set_child(GTK_WINDOW(sheet_window), both);
            GtkEventController* keys = gtk_event_controller_key_new();
            g_signal_connect(keys, "key-pressed", G_CALLBACK(+[](GtkEventControllerKey*, guint key, guint, GdkModifierType, State* state) -> gboolean
            {
                if (key != GDK_KEY_Escape) return FALSE;
                gtk_window_close(GTK_WINDOW(state->sheet_window));
                return TRUE;
            }), this);
            gtk_widget_add_controller(sheet_window, keys);
        }
        if (!open && !gtk_widget_get_visible(sheet_window)) return;
        gtk_window_set_title(GTK_WINDOW(sheet_window), title.c_str());
        pages_of_sheet->nodes(all, chosen), pages_of_sheet->form(head, text, form);
        if (open) gtk_window_present(GTK_WINDOW(sheet_window));
    }

    void restyle()
    {
        char size[32];
        std::snprintf(size, sizeof size, "%.1fpt", letters);
        std::string css = "button.m00nny-tile { padding: 3px 1px; } .m00nny-tools button, .m00nny-hand button { padding: 3px 5px; min-height: 0; }"
            " .m00nny-tools { padding: 2px 6px; } .m00nny-tools button:not(:hover):not(:active):not(:checked), button.m00nny-tile:not(:hover):not(:active):not(:checked) { background: none; border-color: transparent; box-shadow: none; } .m00nny-hand flowboxchild { padding: 1px; } .m00nny-small { padding: 1px 6px; min-height: 0; min-width: 0; }"
            " .m00nny-tab { border-bottom: 2px solid transparent; } .m00nny-here { border-bottom-color: #2a5da8; } .m00nny-here button { font-weight: bold; }"
            " .m00nny-side { padding: 4px; } .m00nny-side row { padding: 1px 2px; } .m00nny-find { padding: 4px; } .m00nny-hint { padding: 3px 8px; font-size: 9.5pt; } .m00nny-wrong { color: #b3261e; }"
            " .m00nny-tree row { padding: 1px 4px; min-height: 0; } .m00nny-tree button { padding: 0 6px; margin: 0; min-height: 0; min-width: 0; } .m00nny-form { padding: 10px; } .m00nny-form entry, .m00nny-form button { min-height: 26px; padding-top: 0; padding-bottom: 0; }"
            " .m00nny-sub { background-color: @theme_bg_color; border: 1px solid alpha(#000, 0.35); border-radius: 6px; box-shadow: 0 4px 14px alpha(#000, 0.3); }"
            " .m00nny-grip { padding: 1px 8px; background-color: alpha(#2a5da8, 0.16); color: alpha(currentColor, 0.55); } .m00nny-corner { padding: 0 3px; font-size: 8pt; color: alpha(currentColor, 0.5); }"
            " .m00nny-to-left { box-shadow: inset 90px 0 0 -10px alpha(#2a5da8, 0.35); } .m00nny-to-right { box-shadow: inset -90px 0 0 -10px alpha(#2a5da8, 0.35); }"
            " .m00nny-to-above { box-shadow: inset 0 80px 0 -10px alpha(#2a5da8, 0.35); } .m00nny-to-below { box-shadow: inset 0 -80px 0 -10px alpha(#2a5da8, 0.35); } .m00nny-to-behind { box-shadow: inset 0 0 0 6px alpha(#2a5da8, 0.55); }"
            " .m00nny-book > header { padding: 0 2px; } .m00nny-book > header > tabs { min-height: 6px; } .m00nny-book > header > tabs > tab { padding: 0 10px; margin: 0; min-height: 24px; } .m00nny-mode { padding: 2px 8px; font-weight: bold; color: #2a5da8; }"
            " window, popover { font-family: " + face_of(theme().face, false) + "; } .m00nny-mode, .monospace, textview.m00nny-script { font-family: " + face_of(theme().script_face, true) + "; } textview.m00nny-script { font-size: " + std::string(size) + "; }";
        if (theme().dark)                       // the same blue, as it reads on dark
            for (const auto& [from, to] : {std::pair<std::string, std::string>{"#2a5da8", "#7ab0f5"}, {"#b3261e", "#f28b82"}})
                for (std::size_t p = css.find(from); p != css.npos; p = css.find(from, p + to.size())) css.replace(p, from.size(), to);
        gtk_css_provider_load_from_data(style, css.c_str(), -1);            // load_from_string is of GTK 4.12
    }

    void set_tools(const std::vector<ToolButton>& all)
    {
        if (!tool_row) return;
        while (GtkWidget* child = gtk_widget_get_first_child(tool_row)) gtk_box_remove(GTK_BOX(tool_row), child);
        for (const ToolButton& one : all)
        {
            if (one.id.empty()) { gtk_box_append(GTK_BOX(tool_row), gtk_separator_new(GTK_ORIENTATION_VERTICAL)); continue; }
            GtkWidget *button = gtk_button_new(), *inside = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4), *area = gtk_drawing_area_new(), *name = gtk_label_new(one.label.c_str());
            tool_glyphs[one.id] = one.strokes;
            gtk_drawing_area_set_content_width(GTK_DRAWING_AREA(area), 20), gtk_drawing_area_set_content_height(GTK_DRAWING_AREA(area), 20);
            gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(area), [](GtkDrawingArea* a, cairo_t* cr, int w, int h, gpointer data)
                { draw_strokes(GTK_WIDGET(a), cr, w, h, *static_cast<const std::vector<Stroke>*>(data)); }, &tool_glyphs[one.id], nullptr);
            gtk_box_append(GTK_BOX(inside), area);
            gtk_box_append(GTK_BOX(inside), name);
            gtk_widget_set_visible(name, worded);
            names.push_back(name);
            gtk_button_set_child(GTK_BUTTON(button), inside);
            gtk_button_set_has_frame(GTK_BUTTON(button), FALSE);
            gtk_widget_set_focus_on_click(button, FALSE);
            gtk_widget_set_tooltip_text(button, one.help.c_str());
            g_object_set_data_full(G_OBJECT(button), "id", g_strdup(one.id.c_str()), g_free);
            g_signal_connect(button, "clicked", G_CALLBACK(+[](GtkButton* b, State* state)
                { if (state->menus.chosen) state->menus.chosen(std::string(static_cast<const char*>(g_object_get_data(G_OBJECT(b), "id")))); }), this);
            gtk_box_append(GTK_BOX(tool_row), button);
        }
    }

    // what moves when it is told to: a button for each, with its key and where it is now
    void set_actions(const std::vector<ActionButton>& all)
    {
        if (!action_row) return;
        GtkWidget* child = gtk_widget_get_first_child(action_row);
        bool same = true;                       // the same ones as before only say something else: a button that is being pressed stays
        std::size_t i = 0;
        for (GtkWidget* one = child; one && same; one = gtk_widget_get_next_sibling(one), i++)
            same = i < all.size() && all[i].id == static_cast<const char*>(g_object_get_data(G_OBJECT(one), "id"));
        if (!same || i != all.size())
        {
            while (GtkWidget* one = gtk_widget_get_first_child(action_row)) gtk_flow_box_remove(GTK_FLOW_BOX(action_row), one);
            for (const ActionButton& one : all)
            {
                GtkWidget* button = gtk_button_new_with_label("");
                gtk_widget_set_focus_on_click(button, FALSE);
                gtk_flow_box_append(GTK_FLOW_BOX(action_row), button);
                GtkWidget* row = gtk_widget_get_parent(button);
                gtk_widget_set_focusable(row, FALSE);
                g_object_set_data_full(G_OBJECT(row), "id", g_strdup(one.id.c_str()), g_free);
                g_signal_connect(button, "clicked", G_CALLBACK(+[](GtkButton* b, State* state)
                {
                    const std::string id = static_cast<const char*>(g_object_get_data(G_OBJECT(gtk_widget_get_parent(GTK_WIDGET(b))), "id"));
                    if (state->owner && state->owner->on_event) state->guard([&] { state->owner->on_event("action", id, 0); });
                }), this);
            }
        }
        child = gtk_widget_get_first_child(action_row);
        for (const ActionButton& one : all)
        {
            GtkWidget* button = gtk_flow_box_child_get_child(GTK_FLOW_BOX_CHILD(child));
            gtk_button_set_label(GTK_BUTTON(button), one.label.c_str());
            if (one.on) gtk_widget_add_css_class(button, "suggested-action");
            else gtk_widget_remove_css_class(button, "suggested-action");
            child = gtk_widget_get_next_sibling(child);
        }
        gtk_widget_set_visible(action_row, !all.empty());
    }

    void look(bool words, double size)
    {
        worded = words, letters = std::clamp(size, 6.0, 32.0);
        for (const auto& [name, entry] : entries)
            for (GtkWidget* tile : entry.tiles) gtk_widget_set_visible(gtk_widget_get_last_child(gtk_button_get_child(GTK_BUTTON(tile))), words);
        for (GtkWidget* one = tool_row ? gtk_widget_get_first_child(tool_row) : nullptr; one; one = gtk_widget_get_next_sibling(one))
            if (GTK_IS_BUTTON(one)) gtk_widget_set_visible(gtk_widget_get_last_child(gtk_button_get_child(GTK_BUTTON(one))), words);
        restyle();
    }

    // the theme is another
    void dress()
    {
#if GTK_CHECK_VERSION(4, 20, 0)
        g_object_set(gtk_settings_get_default(), "gtk-interface-color-scheme", theme().dark ? GTK_INTERFACE_COLOR_SCHEME_DARK : GTK_INTERFACE_COLOR_SCHEME_LIGHT, nullptr);
#else
        g_object_set(gtk_settings_get_default(), "gtk-application-prefer-dark-theme", static_cast<gboolean>(theme().dark), nullptr);
#endif
        restyle();
        if (script) script->dye();
        redraw_field(), redraw_plot();
        const std::function<void(GtkWidget*)> all = [&](GtkWidget* one) { gtk_widget_queue_draw(one); for (GtkWidget* c = gtk_widget_get_first_child(one); c; c = gtk_widget_get_next_sibling(c)) all(c); };
        all(window);
    }

    void ask_face(const std::string& kind, const std::string& title, const std::string& start)
    {
        struct Asked { std::shared_ptr<State> state; std::string kind; };
        GtkFontDialog* dialog = gtk_font_dialog_new();
        gtk_font_dialog_set_title(dialog, title.c_str());
        if (kind == "script face")              // letters of one width alone
            gtk_font_dialog_set_filter(dialog, GTK_FILTER(gtk_custom_filter_new([](gpointer item, gpointer) -> gboolean
            {
                PangoFontFamily* of = PANGO_IS_FONT_FACE(item) ? pango_font_face_get_family(PANGO_FONT_FACE(item)) : PANGO_IS_FONT_FAMILY(item) ? PANGO_FONT_FAMILY(item) : nullptr;
                return !of || pango_font_family_is_monospace(of);
            }, nullptr, nullptr)));
        PangoFontFamily* now = nullptr;
        if (!start.empty()) now = pango_font_map_get_family(pango_context_get_font_map(gtk_widget_get_pango_context(window)), start.c_str());
        gtk_font_dialog_choose_family(dialog, GTK_WINDOW(window), now, nullptr, [](GObject* source, GAsyncResult* result, gpointer data)
        {
            const std::unique_ptr<Asked> asked(static_cast<Asked*>(data));
            PangoFontFamily* chosen = gtk_font_dialog_choose_family_finish(GTK_FONT_DIALOG(source), result, nullptr);
            if (!chosen) return;
            const std::string name = pango_font_family_get_name(chosen);
            g_object_unref(chosen);
            State& s = *asked->state;
            if (s.owner && s.owner->on_event) s.guard([&] { s.owner->on_event(asked->kind, name, 0); });
        }, new Asked{shared_from_this(), kind});
        g_object_unref(dialog);
    }

    void ask_path(const std::string& kind, const std::string& title, const std::string& start)
    {
        if (kind == "face" || kind == "script face") return ask_face(kind, title, start);
        if (!has_file_dialogs()) return ask_typed(title, start, [kind](State& s, const std::string& path)
            { if (s.owner && s.owner->on_event) s.guard([&] { s.owner->on_event(kind, path, 0); }); });
        struct Asked { std::shared_ptr<State> state; std::string kind; };
        GtkFileDialog* dialog = gtk_file_dialog_new();
        gtk_file_dialog_set_title(dialog, title.c_str());
        const std::unique_ptr<GFile, Unref> at(start.empty() ? nullptr : g_file_new_for_path(start.c_str()));
        auto* asked = new Asked{shared_from_this(), kind};
        const auto done = [](GObject* source, GAsyncResult* result, gpointer data)
        {
            const std::unique_ptr<Asked> a(static_cast<Asked*>(data));
            const bool folder = a->kind == "folder";
            const std::unique_ptr<GFile, Unref> file((folder ? gtk_file_dialog_select_folder_finish : gtk_file_dialog_save_finish)(GTK_FILE_DIALOG(source), result, nullptr));
            const std::unique_ptr<char, Free> path(file ? g_file_get_path(file.get()) : nullptr);
            State& state = *a->state;
            if (path && state.window && state.owner && state.owner->on_event) state.guard([&] { state.owner->on_event(a->kind, path.get(), 0); });
        };
        if (kind == "folder")
        {
            if (at) gtk_file_dialog_set_initial_folder(dialog, at.get());
            gtk_file_dialog_select_folder(dialog, GTK_WINDOW(window), nullptr, done, asked);
        }
        else
        {
            if (at) gtk_file_dialog_set_initial_file(dialog, at.get());
            gtk_file_dialog_save(dialog, GTK_WINDOW(window), nullptr, done, asked);
        }
        g_object_unref(dialog);
    }

    void question(const std::string& id, const std::string& text, const std::string& detail, const std::vector<std::string>& answers)
    {
        struct Asked { std::shared_ptr<State> state; std::string id; };
        GtkAlertDialog* dialog = gtk_alert_dialog_new("%s", text.c_str());
        gtk_alert_dialog_set_detail(dialog, detail.c_str());
        std::vector<const char*> all;
        for (const std::string& one : answers) all.push_back(one.c_str());
        all.push_back(nullptr);
        gtk_alert_dialog_set_buttons(dialog, all.data());
        gtk_alert_dialog_set_cancel_button(dialog, static_cast<int>(answers.size()) - 1);
        gtk_alert_dialog_choose(dialog, GTK_WINDOW(window), nullptr, [](GObject* source, GAsyncResult* result, gpointer data)
        {
            const std::unique_ptr<Asked> a(static_cast<Asked*>(data));
            const int which = gtk_alert_dialog_choose_finish(GTK_ALERT_DIALOG(source), result, nullptr);
            State& state = *a->state;
            if (state.window && state.owner && state.owner->on_event) state.guard([&] { state.owner->on_event("answer", a->id, which); });
        }, new Asked{shared_from_this(), id});
        g_object_unref(dialog);
    }

    bool known(const std::string& group) const
    {
        return std::any_of(options.groups.begin(), options.groups.end(), [&](const Group& g) { return g.name == group; });
    }

    void build()
    {
        style = gtk_css_provider_new();
        even_letters();
        restyle();
        gtk_style_context_add_provider_for_display(gdk_display_get_default(), GTK_STYLE_PROVIDER(style), GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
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

        if (options.desk)
        {
            GtkWidget *over = build_over(), *plot = build_plot();
            build_desk(over, plot);
            return take_files();
        }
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
        for (auto& [name, entry] : entries) if (entry.lines) entry.lines->dispose();
        menus.dispose();
        GtkWidget* gone = window;
        if (outline) outline->dispose();
        if (pages_of_sheet) pages_of_sheet->dispose();
        if (sheet_window) gtk_window_destroy(GTK_WINDOW(std::exchange(sheet_window, nullptr)));
        if (dock) dock->dispose();
        gtk_window_destroy(GTK_WINDOW(gone));
        dock.reset();
        if (style) g_object_unref(std::exchange(style, nullptr));
        script = nullptr, tool_row = action_row = nullptr;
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
    find_schemas();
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
        if (found != s.entries.end() && found->second.lines) found->second.lines->mark(found->second.lines->main(), first, last);
    });
}

std::string Window::text(const std::string& name) const
{
    const auto found = state->entries.find(name);
    return found == state->entries.end() || !found->second.lines ? std::string() : found->second.lines->read(found->second.lines->main());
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

void Window::fault(std::string text) { state->post([text = std::move(text)](State& s) { s.fail(text); }); }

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

void Window::tree(std::vector<Node> all, std::string chosen) { state->post([=](State& s) { if (s.outline) s.outline->nodes(all, chosen); }); }
void Window::form(std::string title, std::string text, std::vector<Setting> all) { state->post([=](State& s) { if (s.outline) s.outline->form(title, text, all); }); }
void Window::sheet(std::string title, std::vector<Node> pages, std::string chosen, std::string head, std::string text, std::vector<Setting> all, bool open)
{
    state->post([=](State& s) { s.sheet(title, pages, chosen, head, text, all, open); });
}
void Window::log(std::string line, bool wrong) { state->post([=](State& s) { if (s.log) s.log->add(line, wrong); }); }

void Window::menus(std::vector<MenuItem> all)
{
    state->post([=](State& s) { if (s.menus.bar) s.menus.set(s.window, all); });
}

void Window::tick(const std::string& id, bool on)
{
    state->post([=](State& s) { s.menus.tick(id, on); });
}

void Window::tools(std::vector<ToolButton> all)
{
    state->post([=](State& s) { s.set_tools(all); });
}

void Window::actions(std::vector<ActionButton> all)
{
    state->post([=](State& s) { s.set_actions(all); });
}

void Window::arrange(std::string layout)
{
    state->post([=](State& s) { if (s.dock) s.dock->arrange(layout); });
}

void Window::letters(bool words, double size)
{
    state->post([=](State& s) { s.look(words, size); });
}

void Window::palette(std::vector<float> colors) { state->post([colors = std::move(colors)](State& s) { s.field_view.colors = colors; s.redraw_field(); }); }

void Window::look(bool dark, std::string face, std::string script_face)
{
    state->post([=](State& s) { theme().dark = dark, theme().face = face, theme().script_face = script_face; s.dress(); });
}

void Window::ask(std::string kind, std::string title, std::string start)
{
    state->post([=](State& s) { s.ask_path(kind, title, start); });
}

void Window::question(std::string id, std::string text, std::string detail, std::vector<std::string> answers)
{
    state->post([=](State& s) { s.question(id, text, detail, answers); });
}

void Window::open(std::string key, std::string title, std::string text)
{
    state->deliver(key, text, [=](State& s) { if (s.script) s.script->open(key, title, text); });
}

void Window::close(std::string key)
{
    state->post([=](State& s) { if (s.script) s.script->close(key); });
}

void Window::show(std::string key)
{
    state->post([=](State& s) { if (s.script) s.script->show(key); });
}

void Window::title(std::string key, std::string title, bool changed, bool main)
{
    state->post([=](State& s) { if (s.script) s.script->title(key, title, changed, main); });
}

void Window::write_file(std::string key, std::string text)
{
    state->deliver(key, text, [=](State& s) { if (s.script) s.script->write(key, text); });
}

void Window::problems(std::string key, std::vector<Problem> all)
{
    state->post([=](State& s) { if (s.script) s.script->problems(key, all); });
}

void Window::offer(long from, std::vector<Offer> all)
{
    state->post([=](State& s) { if (s.script) s.script->offer(from, all); });
}

void Window::hint(std::string markup, std::string wrong)
{
    state->post([=](State& s) { if (s.script) s.script->hint(markup, wrong); });
}

void Window::words(std::vector<std::string> all)
{
    state->post([=](State& s) { if (s.script) s.script->words(all); });
}

void Window::parts(std::vector<Part> all)
{
    state->post([=](State& s) { if (s.script) s.script->parts(all); });
}

void Window::files(std::vector<Part> all)
{
    state->post([=](State& s) { if (s.script) s.script->files(all); });
}

void Window::side(bool on)
{
    state->post([=](State& s) { if (s.script) s.script->side(on); });
}

void Window::point(std::string key, long line, long column)
{
    state->post([=](State& s) { if (s.dock) s.dock->front("script"); if (s.script) s.script->go(key, line, column); });
}

void Window::act(std::string what)
{
    state->post([=](State& s) { if (what == "field") gtk_widget_grab_focus(s.field_text); else if (s.script) s.script->act(what); });
}

void Window::say(std::vector<std::pair<std::string, std::string>> texts)
{
    state->post([=](State& s) { if (s.script) s.script->say({texts.begin(), texts.end()}); });
}

std::string Window::layout() const { return state->dock ? state->dock->layout() : std::string(); }
std::string Window::read(const std::string& key) const
{
    {
        std::lock_guard<std::mutex> lock(state->text_mutex);
        if (const auto one = state->on_way.find(key); one != state->on_way.end()) return one->second.second;
    }
    return state->script ? state->script->read(key) : std::string();
}
std::string Window::shown() const { return state->script ? state->script->shown() : std::string(); }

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
void Window::fault(std::string) {}
void Window::set(const std::string&, Value, bool) {}
void Window::show_only(std::vector<std::string>) {}
void Window::summary(const std::string&, std::string) {}
void Window::axes(std::string, std::string) {}
void Window::step(const std::string&) {}
void Window::save(std::string) {}
void Window::tree(std::vector<Node>, std::string) {}
void Window::form(std::string, std::string, std::vector<Setting>) {}
void Window::log(std::string, bool) {}
void Window::sheet(std::string, std::vector<Node>, std::string, std::string, std::string, std::vector<Setting>, bool) {}
void Window::menus(std::vector<MenuItem>) {}
void Window::tick(const std::string&, bool) {}
void Window::tools(std::vector<ToolButton>) {}
void Window::actions(std::vector<ActionButton>) {}
void Window::arrange(std::string) {}
std::string Window::layout() const { return {}; }
void Window::letters(bool, double) {}
void Window::palette(std::vector<float>) {}
void Window::look(bool, std::string, std::string) {}
void Window::ask(std::string, std::string, std::string) {}
void Window::question(std::string, std::string, std::string, std::vector<std::string>) {}
void Window::open(std::string, std::string, std::string) {}
void Window::close(std::string) {}
void Window::show(std::string) {}
void Window::title(std::string, std::string, bool, bool) {}
std::string Window::read(const std::string&) const { return {}; }
std::string Window::shown() const { return {}; }
void Window::write_file(std::string, std::string) {}
void Window::problems(std::string, std::vector<Problem>) {}
void Window::offer(long, std::vector<Offer>) {}
void Window::hint(std::string, std::string) {}
void Window::words(std::vector<std::string>) {}
void Window::parts(std::vector<Part>) {}
void Window::files(std::vector<Part>) {}
void Window::side(bool) {}
void Window::point(std::string, long, long) {}
void Window::act(std::string) {}
void Window::say(std::vector<std::pair<std::string, std::string>>) {}
void Window::submit(const std::string&, std::function<void()>) {}
std::string Window::status() const { return {}; }
std::string Window::trouble() const { return {}; }

} // namespace m00nny::gui

#endif

bool m00nny::gui::Window::cancelled() { return m00nny::gui::Worker::current().cancelled(); }
