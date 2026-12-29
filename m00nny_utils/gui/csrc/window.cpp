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

constexpr int PLOT_HEIGHT = 220, PANEL_WIDTH = 330, MARGIN = 14, SETTLE = 60, BEAT = 200;   // pixels; milliseconds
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
        State* state = nullptr;
    };

    Window* owner = nullptr;
    WindowOptions options;
    GtkWidget *window = nullptr, *field_area = nullptr, *plot_area = nullptr, *plot_text = nullptr, *status_label = nullptr;
    GMainLoop* loop = nullptr;
    std::map<std::string, Entry> entries;

    FieldView field_view;
    PlotView plot_view;
    Plot plot;
    bool plot_shown = false;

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
            GtkWidget* widget;
            GtkAdjustment* adjustment;
            if (c.low && c.high)
            {
                widget = gtk_scale_new_with_range(GTK_ORIENTATION_HORIZONTAL, *c.low, *c.high, step);
                gtk_scale_set_draw_value(GTK_SCALE(widget), TRUE);
                gtk_scale_set_value_pos(GTK_SCALE(widget), GTK_POS_RIGHT);
                gtk_scale_set_digits(GTK_SCALE(widget), digits);
                adjustment = gtk_range_get_adjustment(GTK_RANGE(widget));
            }
            else
            {
                widget = gtk_spin_button_new_with_range(c.low.value_or(-1e9), c.high.value_or(1e9), step);
                gtk_spin_button_set_digits(GTK_SPIN_BUTTON(widget), static_cast<guint>(digits));
                adjustment = gtk_spin_button_get_adjustment(GTK_SPIN_BUTTON(widget));
            }
            gtk_adjustment_set_value(adjustment, value);
            g_signal_connect(adjustment, "value-changed", G_CALLBACK(+[](GtkAdjustment* a, Entry* e)
            {
                const double v = gtk_adjustment_get_value(a);
                if (e->control.kind == Control::INTEGER) return e->state->changed(e->control.name, std::lround(v));
                const double power = std::pow(10.0, digits_of(e->control.step > 0 ? e->control.step : 0.01));
                e->state->changed(e->control.name, std::round(v * power) / power);
            }), &entry);
            return widget;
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
        case Control::CHOICE: gtk_drop_down_set_selected(GTK_DROP_DOWN(entry.widget), static_cast<guint>(std::get<long>(value))); break;
        case Control::INTEGER:
        case Control::REAL:
        {
            const double v = entry.control.kind == Control::INTEGER ? static_cast<double>(std::get<long>(value)) : std::get<double>(value);
            gtk_adjustment_set_value(GTK_IS_RANGE(entry.widget) ? gtk_range_get_adjustment(GTK_RANGE(entry.widget))
                                     : gtk_spin_button_get_adjustment(GTK_SPIN_BUTTON(entry.widget)), v);
            break;
        }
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

    GtkWidget* build_panel()
    {
        GtkWidget* panel = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
        gtk_widget_set_margin_start(panel, MARGIN);
        gtk_widget_set_margin_end(panel, MARGIN);
        gtk_widget_set_margin_top(panel, MARGIN);
        gtk_widget_set_margin_bottom(panel, MARGIN);
        for (const Control& control : options.controls)
        {
            Entry& entry = entries[control.name];
            entry.control = control;
            entry.widget = widget_for(entry);
            entry.row = gtk_box_new(control.kind == Control::SWITCH ? GTK_ORIENTATION_HORIZONTAL : GTK_ORIENTATION_VERTICAL, 2);
            GtkWidget* label = gtk_label_new(control.label.c_str());
            gtk_label_set_xalign(GTK_LABEL(label), 0);
            gtk_label_set_mnemonic_widget(GTK_LABEL(label), entry.widget);
            gtk_widget_set_hexpand(label, TRUE);
            if (!control.help.empty()) gtk_widget_set_tooltip_text(entry.row, control.help.c_str());
            gtk_box_append(GTK_BOX(entry.row), label);
            gtk_box_append(GTK_BOX(entry.row), entry.widget);
            gtk_box_append(GTK_BOX(panel), entry.row);
        }
        GtkWidget* scroll = gtk_scrolled_window_new();
        gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(scroll), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
        gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(scroll), panel);
        gtk_widget_set_size_request(scroll, PANEL_WIDTH, -1);
        gtk_widget_set_hexpand(scroll, FALSE);      // its labels ask for width; the picture is to have it
        return scroll;
    }

    void build()
    {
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
        for (GtkWidget* widget : {field_area, build_plot(), status_label}) gtk_box_append(GTK_BOX(shown), widget);
        GtkWidget* row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0);
        gtk_box_append(GTK_BOX(row), shown);
        if (!options.controls.empty())
        {
            gtk_box_append(GTK_BOX(row), gtk_separator_new(GTK_ORIENTATION_VERTICAL));
            gtk_box_append(GTK_BOX(row), build_panel());
        }
        gtk_window_set_child(GTK_WINDOW(window), row);
    }

    void take_down()
    {
        if (!window) return;
        if (settle) g_source_remove(settle);
        settle = 0;
        set_turn(0);
        gtk_window_destroy(GTK_WINDOW(window));
        window = field_area = plot_area = plot_text = status_label = nullptr;
        entries.clear();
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
    state->post([image = std::move(image)](State& s) { s.field_view.set(image); gtk_gl_area_queue_render(GTK_GL_AREA(s.field_area)); });
}

void Window::magnitude(bool on)
{
    state->post([on](State& s) { s.field_view.magnitude = on; gtk_gl_area_queue_render(GTK_GL_AREA(s.field_area)); });
}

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
void Window::turning(double) {}
void Window::curves(std::vector<Curve>) {}
void Window::marker(std::optional<double>) {}
void Window::status(std::string) {}
void Window::set(const std::string&, Value, bool) {}
void Window::show_only(std::vector<std::string>) {}
void Window::save(std::string) {}
void Window::submit(const std::string&, std::function<void()>) {}
std::string Window::status() const { return {}; }
std::string Window::trouble() const { return {}; }

} // namespace m00nny::gui

#endif

bool m00nny::gui::Window::cancelled() { return m00nny::gui::Worker::current().cancelled(); }
