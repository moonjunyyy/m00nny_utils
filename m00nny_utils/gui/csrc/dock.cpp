#include "dock.h"

#ifdef LIBM00NNY_GTK
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <utility>

namespace m00nny::gui {

namespace {
constexpr const char* TOGETHER = "m00nny-panes";
constexpr const char* SIDES[] = {"left", "right", "above", "below", "behind"};
constexpr double EDGE = 0.28;                           // of a pane, from its side, where one that is let go comes beside it
const char* name_of(GtkWidget* pane) { return static_cast<const char*>(g_object_get_data(G_OBJECT(pane), "pane")); }
int pages(GtkWidget* book) { return gtk_notebook_get_n_pages(GTK_NOTEBOOK(book)); }
GtkWidget* page(GtkWidget* book, int i) { return gtk_notebook_get_nth_page(GTK_NOTEBOOK(book), i); }
double number(GtkWidget* one, const char* name) { return g_ascii_strtod(static_cast<const char*>(g_object_get_data(G_OBJECT(one), name)) ? static_cast<const char*>(g_object_get_data(G_OBJECT(one), name)) : "0", nullptr); }
void number(GtkWidget* one, const char* name, double value) { char text[40]; g_ascii_dtostr(text, sizeof text, value); g_object_set_data_full(G_OBJECT(one), name, g_strdup(text), g_free); }
GtkWidget* small_button(const char* text, const std::string& tip)
{
    GtkWidget* made = gtk_button_new_with_label(text);
    gtk_button_set_has_frame(GTK_BUTTON(made), FALSE);
    gtk_widget_add_css_class(made, "m00nny-small");
    gtk_widget_set_focus_on_click(made, FALSE);
    gtk_widget_set_valign(made, GTK_ALIGN_CENTER);
    if (!tip.empty()) gtk_widget_set_tooltip_text(made, tip.c_str());
    return made;
}
}

Dock::Dock()
{
    over = gtk_overlay_new(), holder = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_overlay_set_child(GTK_OVERLAY(over), holder);
    gtk_widget_set_vexpand(over, TRUE), gtk_widget_set_hexpand(over, TRUE);
}

void Dock::owner(GtkWindow* of, const std::map<std::string, std::string>& all) { window = of, words = all; }

GtkWidget* Dock::book()
{
    GtkWidget* made = gtk_notebook_new();
    gtk_notebook_set_group_name(GTK_NOTEBOOK(made), TOGETHER);
    gtk_notebook_set_scrollable(GTK_NOTEBOOK(made), TRUE);
    gtk_notebook_set_show_border(GTK_NOTEBOOK(made), FALSE);
    gtk_widget_add_css_class(made, "m00nny-book");
    gtk_widget_set_vexpand(made, TRUE), gtk_widget_set_hexpand(made, TRUE);
    for (const char* signal : {"page-added", "page-removed", "page-reordered"})
        g_signal_connect(made, signal, G_CALLBACK(+[](GtkNotebook*, GtkWidget*, guint, Dock* self) { self->soon(); }), this);
    g_signal_connect(made, "create-window", G_CALLBACK(+[](GtkNotebook*, GtkWidget* pane, Dock* self) -> GtkNotebook*
    {
        GtkWidget* one = self->book();
        self->window_for(one, std::max(420, gtk_widget_get_width(pane)), std::max(320, gtk_widget_get_height(pane)));
        return GTK_NOTEBOOK(one);
    }), this);
    // what can be done with the pane that is in front, at the end of the row of titles
    GtkWidget* row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0);
    const auto word = [&](const char* name) { const auto found = words.find(name); return found == words.end() ? std::string(name) : found->second; };
    const std::pair<const char*, const char*> all[] = {{"\u25a3", "sub"}, {"\u2197", "float"}, {"\u00d7", "away"}};
    for (const auto& [sign, what] : all)
    {
        GtkWidget* one = small_button(sign, word(what));
        g_object_set_data(G_OBJECT(one), "what", const_cast<char*>(what)), g_object_set_data(G_OBJECT(one), "book", made);
        g_signal_connect(one, "clicked", G_CALLBACK(+[](GtkButton* b, Dock* self)
        {
            GtkWidget* at = GTK_WIDGET(g_object_get_data(G_OBJECT(b), "book"));
            const int now = gtk_notebook_get_current_page(GTK_NOTEBOOK(at));
            const std::string what = static_cast<const char*>(g_object_get_data(G_OBJECT(b), "what"));
            if (now < 0) return;
            const std::string name = name_of(page(at, now));
            self->place(name, self->kind_of(at) == what ? "home" : what);       // once more: back
        }), this);
        gtk_box_append(GTK_BOX(row), one);
    }
    gtk_notebook_set_action_widget(GTK_NOTEBOOK(made), row, GTK_PACK_END);
    books.push_back(made);
    return made;
}

std::string Dock::kind_of(GtkWidget* one) const
{
    if (g_object_get_data(G_OBJECT(one), "sub")) return "sub";
    if (g_object_get_data(G_OBJECT(one), "window")) return "float";
    return "docked";
}

GtkWidget* Dock::window_for(GtkWidget* one, int width, int height)
{
    GtkWidget* made = gtk_window_new();
    gtk_window_set_default_size(GTK_WINDOW(made), width, height);
    if (window) gtk_window_set_title(GTK_WINDOW(made), gtk_window_get_title(window));
    gtk_window_set_child(GTK_WINDOW(made), one);
    g_object_set_data(G_OBJECT(made), "book", one), g_object_set_data(G_OBJECT(one), "window", made);
    g_signal_connect(made, "close-request", G_CALLBACK(+[](GtkWindow* w, Dock* self) -> gboolean      // what is in it goes back
    {
        GtkWidget* held = GTK_WIDGET(g_object_get_data(G_OBJECT(w), "book"));
        while (pages(held)) self->place(name_of(page(held, 0)), "home");
        return TRUE;                            // clean() takes it down
    }), this);
    if (opened) opened(made);
    gtk_window_present(GTK_WINDOW(made));
    return made;
}

void Dock::sub_moved(GtkWidget* sub, int x, int y)
{
    const int wide = gtk_widget_get_width(over), high = gtk_widget_get_height(over);
    if (wide > 1) x = std::clamp(x, 0, std::max(0, wide - 80)), y = std::clamp(y, 0, std::max(0, high - 40));      // its title stays in reach
    gtk_widget_set_margin_start(sub, x), gtk_widget_set_margin_top(sub, y);
}

/* A window within the window: a title to move it by, and a corner to stretch it. */
GtkWidget* Dock::sub_for(GtkWidget* one, int x, int y, int width, int height)
{
    GtkWidget *made = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0), *title = gtk_label_new("\u2630"), *foot = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0), *corner = gtk_label_new("\u25e2");
    gtk_widget_add_css_class(made, "m00nny-sub"), gtk_widget_add_css_class(title, "m00nny-grip"), gtk_widget_add_css_class(corner, "m00nny-corner");
    gtk_widget_set_halign(made, GTK_ALIGN_START), gtk_widget_set_valign(made, GTK_ALIGN_START);
    gtk_widget_set_hexpand(title, TRUE), gtk_label_set_xalign(GTK_LABEL(title), 0.5f);
    gtk_widget_set_halign(corner, GTK_ALIGN_END), gtk_widget_set_hexpand(corner, TRUE);
    gtk_widget_set_cursor_from_name(title, "move"), gtk_widget_set_cursor_from_name(corner, "nwse-resize");
    gtk_box_append(GTK_BOX(foot), corner);
    for (GtkWidget* w : {title, one, foot}) gtk_box_append(GTK_BOX(made), w);
    gtk_widget_set_size_request(made, width, height);
    g_object_set_data(G_OBJECT(one), "sub", made), g_object_set_data(G_OBJECT(made), "dock", this);
    gtk_overlay_add_overlay(GTK_OVERLAY(over), made);
    sub_moved(made, x, y);
    const auto drags = [&](GtkWidget* by, auto begin, auto move)
    {
        GtkGesture* drag = gtk_gesture_drag_new();
        g_signal_connect(drag, "drag-begin", G_CALLBACK(+begin), made), g_signal_connect(drag, "drag-update", G_CALLBACK(+move), made);
        g_signal_connect(drag, "drag-end", G_CALLBACK(+[](GtkGestureDrag*, double, double, GtkWidget* sub) { static_cast<Dock*>(g_object_get_data(G_OBJECT(sub), "dock"))->soon(); }), made);
        gtk_widget_add_controller(by, GTK_EVENT_CONTROLLER(drag));
    };
    drags(title, [](GtkGestureDrag*, double, double, GtkWidget* sub) { number(sub, "at x", gtk_widget_get_margin_start(sub)), number(sub, "at y", gtk_widget_get_margin_top(sub)); },
          [](GtkGestureDrag*, double dx, double dy, GtkWidget* sub)     // it is measured from the title, which has gone along
          { static_cast<Dock*>(g_object_get_data(G_OBJECT(sub), "dock"))->sub_moved(sub, gtk_widget_get_margin_start(sub) + static_cast<int>(dx), gtk_widget_get_margin_top(sub) + static_cast<int>(dy)); });
    drags(corner, [](GtkGestureDrag*, double, double, GtkWidget*) {}, [](GtkGestureDrag*, double dx, double dy, GtkWidget* sub)
    {
        int wide, high;
        gtk_widget_get_size_request(sub, &wide, &high);
        gtk_widget_set_size_request(sub, std::max(220, wide + static_cast<int>(dx)), std::max(140, high + static_cast<int>(dy)));
    });
    GtkGesture* click = gtk_gesture_click_new();        // the one that is pressed lies over the others
    gtk_event_controller_set_propagation_phase(GTK_EVENT_CONTROLLER(click), GTK_PHASE_CAPTURE);
    g_signal_connect(click, "pressed", G_CALLBACK(+[](GtkGestureClick*, int, double, double, GtkWidget* sub) { GtkWidget* parent = gtk_widget_get_parent(sub); if (gtk_widget_get_last_child(parent) != sub) gtk_widget_insert_before(sub, parent, nullptr); }), made);
    gtk_widget_add_controller(made, GTK_EVENT_CONTROLLER(click));
    return made;
}

// the menu of a title
void Dock::ask(GtkWidget* by, const std::string& name)
{
    GtkWidget *popover = gtk_popover_new(), *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    for (const char* place : {"left", "right", "above", "below", "middle", "sub", "float", "away"})
    {
        const auto word = words.find(place);
        GtkWidget* one = gtk_button_new_with_label(word == words.end() ? place : word->second.c_str());
        gtk_button_set_has_frame(GTK_BUTTON(one), FALSE);
        if (GtkWidget* inside = gtk_button_get_child(GTK_BUTTON(one)); GTK_IS_LABEL(inside)) gtk_label_set_xalign(GTK_LABEL(inside), 0);
        g_object_set_data_full(G_OBJECT(one), "pane", g_strdup(name.c_str()), g_free);
        g_object_set_data(G_OBJECT(one), "place", const_cast<char*>(place));
        g_signal_connect(one, "clicked", G_CALLBACK(+[](GtkButton* b, Dock* dock)
        {
            const std::string pane = name_of(GTK_WIDGET(b));
            const std::string to = static_cast<const char*>(g_object_get_data(G_OBJECT(b), "place"));
            gtk_popover_popdown(GTK_POPOVER(gtk_widget_get_ancestor(GTK_WIDGET(b), GTK_TYPE_POPOVER)));
            dock->place(pane, to);
        }), this);
        gtk_box_append(GTK_BOX(box), one);
    }
    gtk_popover_set_child(GTK_POPOVER(popover), box);
    gtk_widget_set_parent(popover, gtk_widget_get_ancestor(by, GTK_TYPE_NOTEBOOK));
    graphene_point_t at;
    const graphene_point_t from = GRAPHENE_POINT_INIT(8, 18);
    if (gtk_widget_compute_point(by, gtk_widget_get_parent(popover), &from, &at))
    {
        const GdkRectangle there{static_cast<int>(at.x), static_cast<int>(at.y), 1, 1};
        gtk_popover_set_pointing_to(GTK_POPOVER(popover), &there);
    }
    g_signal_connect(popover, "closed", G_CALLBACK(+[](GtkPopover* p, gpointer) { g_idle_add([](gpointer q) -> gboolean { gtk_widget_unparent(GTK_WIDGET(q)); return G_SOURCE_REMOVE; }, p); }), nullptr);
    gtk_popover_popup(GTK_POPOVER(popover));
}

GtkWidget* Dock::tab(const std::string& name)
{
    GtkWidget* label = gtk_label_new(panes.at(name).title.c_str());
    g_object_set_data_full(G_OBJECT(label), "pane", g_strdup(name.c_str()), g_free);
    GtkGesture* click = gtk_gesture_click_new();
    gtk_gesture_single_set_button(GTK_GESTURE_SINGLE(click), GDK_BUTTON_SECONDARY);
    g_signal_connect(click, "pressed", G_CALLBACK(+[](GtkGestureClick* g, int, double, double, Dock* self) { GtkWidget* on = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(g)); self->ask(on, name_of(on)); }), this);
    gtk_widget_add_controller(label, GTK_EVENT_CONTROLLER(click));
    return label;
}

void Dock::add(const std::string& name, const std::string& title, GtkWidget* inside, const std::string& home)
{
    GtkWidget* pane = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);        // of its own, so that a title may be let go anywhere on it
    gtk_box_append(GTK_BOX(pane), inside);
    gtk_widget_set_vexpand(inside, TRUE);
    gtk_widget_add_css_class(pane, "m00nny-pane");
    g_object_ref_sink(pane);
    g_object_set_data_full(G_OBJECT(pane), "pane", g_strdup(name.c_str()), g_free);
    panes[name] = {title, home, pane};
    order.push_back(name);

    GtkDropTarget* drop = gtk_drop_target_new(GTK_TYPE_NOTEBOOK_PAGE, GDK_ACTION_MOVE);
    g_object_set_data(G_OBJECT(drop), "dock", this);
    static const auto side_at = [](GtkWidget* on, double x, double y) -> const char*
    {
        const double u = x / std::max(1, gtk_widget_get_width(on)), v = y / std::max(1, gtk_widget_get_height(on)), far[] = {u, 1 - u, v, 1 - v};
        const int least = static_cast<int>(std::min_element(far, far + 4) - far);
        return far[least] < EDGE ? SIDES[least] : SIDES[4];
    };
    static const auto shine = [](GtkWidget* on, const char* side)
    {
        for (const char* one : SIDES) gtk_widget_remove_css_class(on, (std::string("m00nny-to-") + one).c_str());
        if (side) gtk_widget_add_css_class(on, (std::string("m00nny-to-") + side).c_str());
    };
    const auto moved = +[](GtkDropTarget* t, double x, double y, gpointer) -> GdkDragAction { GtkWidget* on = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(t)); shine(on, side_at(on, x, y)); return GDK_ACTION_MOVE; };
    g_signal_connect(drop, "enter", G_CALLBACK(moved), nullptr), g_signal_connect(drop, "motion", G_CALLBACK(moved), nullptr);
    g_signal_connect(drop, "leave", G_CALLBACK(+[](GtkDropTarget* t, gpointer) { shine(gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(t)), nullptr); }), nullptr);
    const auto let_go = +[](GtkDropTarget* t, const GValue* value, double x, double y, gpointer) -> gboolean
    {
        GtkWidget *on = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(t)), *child = nullptr;
        const char* side = side_at(on, x, y);
        shine(on, nullptr);
        GObject* given = G_OBJECT(g_value_get_object(value));
        if (!given) return FALSE;
        g_object_get(given, "child", &child, nullptr);
        if (!child) return FALSE;
        struct Move { Dock* dock; std::string name, other, side; };
        auto* move = new Move{static_cast<Dock*>(g_object_get_data(G_OBJECT(t), "dock")), name_of(child) ? name_of(child) : "", name_of(on), side};
        g_object_unref(child);
        g_idle_add([](gpointer data) -> gboolean        // once the drag has ended
        {
            Move* m = static_cast<Move*>(data);
            if (!m->dock->taken_down) m->dock->beside(m->name, m->other, m->side);
            delete m;
            return G_SOURCE_REMOVE;
        }, move);
        return TRUE;
    };
    g_signal_connect(drop, "drop", G_CALLBACK(let_go), nullptr);
    gtk_widget_add_controller(pane, GTK_EVENT_CONTROLLER(drop));
}

/* While the panes are moved nothing in them has the focus: a GtkPaned looks for it where it is no more. It has it again after. */
struct Calm
{
    GtkWindow* window;
    GtkWidget* had = nullptr;
    explicit Calm(GtkWindow* w) : window(w)
    {
        if (!window || !(had = gtk_window_get_focus(window))) return;
        g_object_ref(had), gtk_window_set_focus(window, nullptr);
    }
    ~Calm()
    {
        if (!had) return;
        if (GTK_WINDOW(gtk_widget_get_ancestor(had, GTK_TYPE_WINDOW)) == window && gtk_widget_get_mapped(had)) gtk_widget_grab_focus(had);
        g_object_unref(had);
    }
    Calm(const Calm&) = delete;
    Calm& operator=(const Calm&) = delete;
};

GtkWidget* Dock::book_of(const std::string& name) const
{
    for (GtkWidget* one : books) if (gtk_notebook_page_num(GTK_NOTEBOOK(one), panes.at(name).widget) >= 0) return one;
    return nullptr;
}

void Dock::take(const std::string& name)
{
    if (GtkWidget* at = book_of(name)) gtk_notebook_remove_page(GTK_NOTEBOOK(at), gtk_notebook_page_num(GTK_NOTEBOOK(at), panes.at(name).widget));
}

void Dock::put(const std::string& name, GtkWidget* at)
{
    GtkWidget* pane = panes.at(name).widget;
    gtk_notebook_append_page(GTK_NOTEBOOK(at), pane, tab(name));
    gtk_notebook_set_tab_reorderable(GTK_NOTEBOOK(at), pane, TRUE);
    gtk_notebook_set_tab_detachable(GTK_NOTEBOOK(at), pane, TRUE);
    gtk_notebook_set_current_page(GTK_NOTEBOOK(at), pages(at) - 1);
}

std::string Dock::where(const std::string& name) const
{
    if (!panes.count(name)) return "";
    GtkWidget* at = book_of(name);
    if (!at) return "away";
    if (const std::string kind = kind_of(at); kind != "docked") return kind;
    if (const auto middle = panes.find("picture"); middle != panes.end() && book_of("picture") == at) return "middle";
    // the side of the picture that it is on
    for (GtkWidget *one = at, *up = gtk_widget_get_parent(at); up && GTK_IS_PANED(up); one = up, up = gtk_widget_get_parent(up))
    {
        const bool starts = gtk_paned_get_start_child(GTK_PANED(up)) == one, across = gtk_orientable_get_orientation(GTK_ORIENTABLE(up)) == GTK_ORIENTATION_HORIZONTAL;
        GtkWidget *other = starts ? gtk_paned_get_end_child(GTK_PANED(up)) : gtk_paned_get_start_child(GTK_PANED(up)), *picture = panes.count("picture") ? book_of("picture") : nullptr;
        if (picture && other && (picture == other || gtk_widget_is_ancestor(picture, other))) return across ? starts ? "left" : "right" : starts ? "above" : "below";
    }
    return "docked";
}

void Dock::share_of(GtkWidget* paned, double share)
{
    number(paned, "share", share);
    gtk_widget_add_tick_callback(paned, [](GtkWidget* one, GdkFrameClock*, gpointer) -> gboolean       // known only once it has a size
    {
        const bool across = gtk_orientable_get_orientation(GTK_ORIENTABLE(one)) == GTK_ORIENTATION_HORIZONTAL;
        const int size = across ? gtk_widget_get_width(one) : gtk_widget_get_height(one);
        if (size <= 40) return G_SOURCE_CONTINUE;
        gtk_paned_set_position(GTK_PANED(one), static_cast<int>(size * number(one, "share")));
        return G_SOURCE_REMOVE;
    }, nullptr, nullptr);
}

void Dock::swap(GtkWidget* old, GtkWidget* with)
{
    GtkWidget* up = gtk_widget_get_parent(old);
    if (up == holder) { gtk_box_remove(GTK_BOX(holder), old); if (with) gtk_box_append(GTK_BOX(holder), with); }
    else if (GTK_IS_PANED(up))
    {
        if (gtk_paned_get_start_child(GTK_PANED(up)) == old) gtk_paned_set_start_child(GTK_PANED(up), with);
        else gtk_paned_set_end_child(GTK_PANED(up), with);
    }
}

static GtkWidget* paned_of(bool across)
{
    GtkWidget* made = gtk_paned_new(across ? GTK_ORIENTATION_HORIZONTAL : GTK_ORIENTATION_VERTICAL);
    gtk_paned_set_wide_handle(GTK_PANED(made), TRUE);
    gtk_paned_set_shrink_start_child(GTK_PANED(made), FALSE), gtk_paned_set_shrink_end_child(GTK_PANED(made), FALSE);
    gtk_widget_set_vexpand(made, TRUE), gtk_widget_set_hexpand(made, TRUE);
    return made;
}

void Dock::split(GtkWidget* at, const std::string& side, GtkWidget* with, double share)
{
    if (!at) { gtk_box_append(GTK_BOX(holder), with); return; }
    const bool across = side == "left" || side == "right", starts = side == "left" || side == "above";
    GtkWidget* made = paned_of(across);
    g_object_ref(at);
    swap(at, made);
    gtk_paned_set_start_child(GTK_PANED(made), starts ? with : at), gtk_paned_set_end_child(GTK_PANED(made), starts ? at : with);
    g_object_unref(at);
    share_of(made, starts ? share : 1 - share);
}

void Dock::beside(const std::string& name, const std::string& other, const std::string& side)
{
    if (!panes.count(name) || !panes.count(other)) return;
    const Calm calm(window);
    GtkWidget *at = book_of(other), *from = book_of(name);
    if (!at || (at == from && (side == "behind" || pages(at) < 2))) return;
    if (side == "behind") { take(name), put(name, at), soon(); return; }
    if (kind_of(at) != "docked") { place(name, side); return; }
    take(name);
    GtkWidget* made = book();
    split(at, side, made, side == "left" || side == "right" ? 0.4 : 0.45);
    put(name, made), soon();
}

void Dock::place(const std::string& name, const std::string& to)
{
    const auto found = panes.find(name);
    if (found == panes.end()) return;
    const std::string goal = to == "home" ? found->second.home : to;
    const Calm calm(window);
    const GtkWidget* now = book_of(name);
    const bool docked = now && kind_of(const_cast<GtkWidget*>(now)) == "docked";
    if (to == "home" && !docked && back(name)) return;
    if (goal == where(name)) { front(name); return; }
    if (docked && (goal == "away" || goal == "sub" || goal == "float")) remember(name);
    GtkWidget* pane = found->second.widget;
    const int width = std::max(380, gtk_widget_get_width(pane)), height = std::max(280, gtk_widget_get_height(pane));
    take(name);
    if (goal == "away") return soon();
    if (goal == "middle" && panes.count("picture") && name != "picture" && book_of("picture")) { put(name, book_of("picture")); return soon(); }
    GtkWidget* made = book();
    if (goal == "float") window_for(made, width, height);
    else if (goal == "sub")
    {
        int many = 0;
        for (GtkWidget* one : books) many += kind_of(one) == "sub";
        const int wide = gtk_widget_get_width(over), high = gtk_widget_get_height(over);
        const int w = wide > 1 ? std::min(width, wide * 3 / 5) : width, h = (high > 1 ? std::min(height, high * 3 / 5) : height) + 40;
        sub_for(made, std::max(20, (wide - w) / 2) + 28 * many, std::max(20, (high - h) / 3) + 28 * many, w, h);
    }
    else
    {
        clean();                                // so that it does not come beside what is empty
        books.push_back(made), books.erase(std::find(books.begin(), books.end() - 1, made));
        split(trunk(), goal == "middle" ? "right" : goal, made, goal == "left" || goal == "right" ? 0.26 : goal == "middle" ? 0.5 : 0.28);
    }
    put(name, made), soon();
}

void Dock::remember(const std::string& name)
{
    GtkWidget *at = book_of(name), *up = at ? gtk_widget_get_parent(at) : nullptr;
    if (!at || kind_of(at) != "docked") return;
    Last& last = panes.at(name).last;
    last.by.clear();
    for (int i = 0; i < pages(at); i++) if (const std::string other = name_of(page(at, i)); other != name) last.by.push_back(other);
    if (!last.by.empty()) { last.side = "behind"; return; }
    if (!GTK_IS_PANED(up)) return;
    const bool starts = gtk_paned_get_start_child(GTK_PANED(up)) == at, across = gtk_orientable_get_orientation(GTK_ORIENTABLE(up)) == GTK_ORIENTATION_HORIZONTAL;
    GtkWidget* beside_ = starts ? gtk_paned_get_end_child(GTK_PANED(up)) : gtk_paned_get_start_child(GTK_PANED(up));
    for (const std::string& one : order) if (GtkWidget* its = book_of(one); its && beside_ && (its == beside_ || gtk_widget_is_ancestor(its, beside_))) last.by.push_back(one);
    last.side = across ? starts ? "left" : "right" : starts ? "above" : "below";
    const int size = across ? gtk_widget_get_width(up) : gtk_widget_get_height(up);
    const double share = size > 40 ? gtk_paned_get_position(GTK_PANED(up)) / static_cast<double>(size) : 0.5;
    last.share = std::clamp(starts ? share : 1 - share, 0.1, 0.9);
}

bool Dock::back(const std::string& name)
{
    const Last& last = panes.at(name).last;
    std::vector<GtkWidget*> there;
    for (const std::string& one : last.by) if (GtkWidget* its = panes.count(one) ? book_of(one) : nullptr; its && kind_of(its) == "docked") there.push_back(its);
    if (there.empty()) return false;
    take(name);
    if (last.side == "behind") { put(name, there[0]), soon(); return true; }
    clean();
    GtkWidget* at = there[0];                   // the least that holds all of them
    const auto holds = [&](GtkWidget* one) { return std::all_of(there.begin(), there.end(), [&](GtkWidget* its) { return its == one || gtk_widget_is_ancestor(its, one); }); };
    while (!holds(at) && GTK_IS_PANED(gtk_widget_get_parent(at))) at = gtk_widget_get_parent(at);
    GtkWidget* made = book();
    split(at, last.side, made, last.share);
    put(name, made), soon();
    return true;
}

void Dock::front(const std::string& name)
{
    if (GtkWidget* at = panes.count(name) ? book_of(name) : nullptr)
    {
        gtk_notebook_set_current_page(GTK_NOTEBOOK(at), gtk_notebook_page_num(GTK_NOTEBOOK(at), panes.at(name).widget));
        if (auto* own = static_cast<GtkWidget*>(g_object_get_data(G_OBJECT(at), "window"))) gtk_window_present(GTK_WINDOW(own));
        if (auto* sub = static_cast<GtkWidget*>(g_object_get_data(G_OBJECT(at), "sub"))) gtk_widget_insert_before(sub, gtk_widget_get_parent(sub), nullptr);
    }
}

void Dock::clean()
{
    for (std::size_t i = books.size(); i-- > 0;)
    {
        GtkWidget* one = books[i];
        if (pages(one)) continue;
        if (!gtk_widget_get_parent(one)) continue;      // it is only now being put somewhere
        books.erase(books.begin() + static_cast<long>(i));
        if (auto* own = static_cast<GtkWidget*>(g_object_get_data(G_OBJECT(one), "window"))) { gtk_window_destroy(GTK_WINDOW(own)); continue; }
        if (auto* sub = static_cast<GtkWidget*>(g_object_get_data(G_OBJECT(one), "sub"))) { gtk_overlay_remove_overlay(GTK_OVERLAY(over), sub); continue; }
        GtkWidget* up = gtk_widget_get_parent(one);
        if (up == holder) { gtk_box_remove(GTK_BOX(holder), one); continue; }
        // what was beside it has the room of both
        GtkWidget* other = gtk_paned_get_start_child(GTK_PANED(up)) == one ? gtk_paned_get_end_child(GTK_PANED(up)) : gtk_paned_get_start_child(GTK_PANED(up));
        g_object_ref(other), g_object_ref(up);
        gtk_paned_set_start_child(GTK_PANED(up), nullptr), gtk_paned_set_end_child(GTK_PANED(up), nullptr);
        swap(up, other);
        g_object_unref(up), g_object_unref(other);
    }
}

void Dock::soon()
{
    if (!later && !taken_down) later = g_idle_add([](gpointer data) -> gboolean
    {
        Dock& self = *static_cast<Dock*>(data);
        self.later = 0;
        if (std::any_of(self.books.begin(), self.books.end(), [](GtkWidget* one) { return !pages(one); })) { const Calm calm(self.window); self.clean(); }
        if (self.changed && !self.quiet) self.changed();
        return G_SOURCE_REMOVE;
    }, this);
}

// ── as text ──

std::string Dock::write(GtkWidget* one) const
{
    if (!one) return "";
    if (GTK_IS_PANED(one))
    {
        const bool across = gtk_orientable_get_orientation(GTK_ORIENTABLE(one)) == GTK_ORIENTATION_HORIZONTAL;
        const std::string a = write(gtk_paned_get_start_child(GTK_PANED(one))), b = write(gtk_paned_get_end_child(GTK_PANED(one)));
        if (a.empty() || b.empty()) return a + b;
        const int size = across ? gtk_widget_get_width(one) : gtk_widget_get_height(one);
        char share[24];
        g_ascii_formatd(share, sizeof share, "%.3f", size > 40 ? static_cast<double>(gtk_paned_get_position(GTK_PANED(one))) / size : number(one, "share"));
        return (across ? "H" : "V") + std::string(share) + "(" + a + "," + b + ")";
    }
    std::string all;
    for (int i = 0; i < pages(one); i++) all += (i ? "+" : "") + std::string(name_of(page(one, i))) + (i && i == gtk_notebook_get_current_page(GTK_NOTEBOOK(one)) ? "*" : "");
    return all;
}

std::string Dock::layout() const
{
    std::ostringstream out;
    for (const std::string& name : order) out << name << '=' << where(name) << ';';
    out << "#tree=" << write(trunk()) << ";#subs=";
    bool more = false;
    for (GtkWidget* one : books)
    {
        const std::string kind = kind_of(one);
        if (kind == "docked" || !pages(one)) continue;
        auto* on = static_cast<GtkWidget*>(g_object_get_data(G_OBJECT(one), kind == "sub" ? "sub" : "window"));
        int wide = gtk_widget_get_width(on), high = gtk_widget_get_height(on);
        if (kind == "sub") gtk_widget_get_size_request(on, &wide, &high);
        out << (more ? "/" : "") << write(one) << ':' << kind << ':' << (kind == "sub" ? gtk_widget_get_margin_start(on) : 0) << ':' << (kind == "sub" ? gtk_widget_get_margin_top(on) : 0) << ':' << wide << ':' << high;
        more = true;
    }
    if (window) out << ";#width=" << gtk_widget_get_width(GTK_WIDGET(window)) << ";#height=" << gtk_widget_get_height(GTK_WIDGET(window));
    return out.str();
}

GtkWidget* Dock::read(const std::string& tree, std::size_t& at, std::vector<std::string>& found)
{
    if (at < tree.size() && (tree[at] == 'H' || tree[at] == 'V') && at + 1 < tree.size() && (g_ascii_isdigit(tree[at + 1]) || tree[at + 1] == '.'))
    {
        const bool across = tree[at] == 'H';
        char* end = nullptr;
        const double share = g_ascii_strtod(tree.c_str() + at + 1, &end);
        at = static_cast<std::size_t>(end - tree.c_str()) + 1;
        GtkWidget* a = read(tree, at, found);
        at += at < tree.size();
        GtkWidget* b = read(tree, at, found);
        at += at < tree.size();
        if (!a || !b) return a ? a : b;
        GtkWidget* made = paned_of(across);
        gtk_paned_set_start_child(GTK_PANED(made), a), gtk_paned_set_end_child(GTK_PANED(made), b);
        share_of(made, std::clamp(share, 0.05, 0.95));
        return made;
    }
    const std::size_t end = std::min(tree.find_first_of(",)", at), tree.size());
    std::istringstream names(tree.substr(at, end - at));
    at = end;
    GtkWidget* made = nullptr;
    int seen = 0;
    for (std::string name; std::getline(names, name, '+');)
    {
        const bool in_front = !name.empty() && name.back() == '*';
        if (in_front) name.pop_back();
        if (!panes.count(name) || std::find(found.begin(), found.end(), name) != found.end()) continue;
        if (!made) made = book();
        take(name), put(name, made), found.push_back(name);
        if (in_front) seen = pages(made) - 1;
    }
    if (made) gtk_notebook_set_current_page(GTK_NOTEBOOK(made), seen);
    return made;
}

void Dock::arrange(const std::string& text)
{
    const Calm calm(window);
    std::istringstream in(text);
    std::string tree, subs;
    std::vector<std::pair<std::string, std::string>> places;
    int width = 0, height = 0;
    for (std::string one; std::getline(in, one, ';');)
    {
        const std::size_t is = one.find('=');
        if (is == std::string::npos) continue;
        const std::string name = one.substr(0, is), value = one.substr(is + 1);
        if (name == "#tree") tree = value == "first" ? first : value;
        else if (name == "#subs") subs = value;
        else if (name == "#width") width = std::atoi(value.c_str());
        else if (name == "#height") height = std::atoi(value.c_str());
        else if (panes.count(name)) places.emplace_back(name, value);
    }
    if (width > 300 && height > 200 && window) gtk_window_set_default_size(window, width, height);
    if (tree.empty()) { for (const auto& [name, value] : places) place(name, value); return; }
    const bool before = std::exchange(quiet, true);
    std::vector<std::string> found;
    for (auto& [name, pane] : panes) take(name);
    std::size_t at = 0;
    GtkWidget *old = trunk(), *made = read(tree, at, found);
    // the old tree is empty now
    for (std::size_t i = books.size(); i-- > 0;) if (old && (books[i] == old || gtk_widget_is_ancestor(books[i], old))) books.erase(books.begin() + static_cast<long>(i));
    if (old) gtk_box_remove(GTK_BOX(holder), old);
    if (made) gtk_box_append(GTK_BOX(holder), made);
    std::istringstream all(subs);
    for (std::string one; std::getline(all, one, '/');)
    {
        std::vector<std::string> parts;
        std::istringstream fields(one);
        for (std::string part; std::getline(fields, part, ':');) parts.push_back(part);
        if (parts.size() < 6) continue;
        std::size_t from = 0;
        if (GtkWidget* held = read(parts[0], from, found))
        {
            const int w = std::max(220, std::atoi(parts[4].c_str())), h = std::max(140, std::atoi(parts[5].c_str()));
            if (parts[1] == "sub") sub_for(held, std::atoi(parts[2].c_str()), std::atoi(parts[3].c_str()), w, h);
            else window_for(held, w, h);
        }
    }
    for (const std::string& name : order)       // what the text does not know, or has at a place of its own
        if (std::find(found.begin(), found.end(), name) == found.end())
        {
            const auto said = std::find_if(places.begin(), places.end(), [&](const auto& p) { return p.first == name; });
            if (said == places.end() || said->second != "away") place(name, "home");
        }
    clean();
    quiet = before;
    soon();
}

void Dock::dispose()
{
    taken_down = true;
    if (later) g_source_remove(std::exchange(later, 0));
    changed = nullptr, opened = nullptr;
    for (GtkWidget* one : std::exchange(books, {}))
    {
        g_signal_handlers_disconnect_by_data(one, this);
        if (auto* own = static_cast<GtkWidget*>(g_object_get_data(G_OBJECT(one), "window"))) gtk_window_destroy(GTK_WINDOW(own));
    }
    for (auto& [name, pane] : panes) g_object_unref(pane.widget);
    panes.clear();
}

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
