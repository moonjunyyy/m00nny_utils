#include "desk.h"
#include "platform.h"

#ifdef LIBM00NNY_GTK
#include <algorithm>
#include <memory>
#include <sstream>

namespace m00nny::gui {

namespace {
constexpr const char* TOGETHER = "m00nny-panes";
const char* name_of(GtkWidget* pane) { return static_cast<const char*>(g_object_get_data(G_OBJECT(pane), "pane")); }
}

// ── panes ──

Dock::Dock()
{
    across = gtk_paned_new(GTK_ORIENTATION_HORIZONTAL), inner = gtk_paned_new(GTK_ORIENTATION_HORIZONTAL), stack = gtk_paned_new(GTK_ORIENTATION_VERTICAL);
    for (const char* place : {"left", "middle", "right", "below"}) books[place] = book(place);
    gtk_paned_set_start_child(GTK_PANED(stack), books["middle"]), gtk_paned_set_end_child(GTK_PANED(stack), books["below"]);
    gtk_paned_set_start_child(GTK_PANED(inner), stack), gtk_paned_set_end_child(GTK_PANED(inner), books["right"]);
    gtk_paned_set_start_child(GTK_PANED(across), books["left"]), gtk_paned_set_end_child(GTK_PANED(across), inner);
    gtk_paned_set_resize_start_child(GTK_PANED(across), FALSE), gtk_paned_set_resize_end_child(GTK_PANED(inner), FALSE), gtk_paned_set_resize_end_child(GTK_PANED(stack), FALSE);
    for (GtkWidget* one : {across, inner, stack}) gtk_paned_set_shrink_start_child(GTK_PANED(one), FALSE), gtk_paned_set_shrink_end_child(GTK_PANED(one), FALSE), gtk_paned_set_wide_handle(GTK_PANED(one), TRUE);
    gtk_widget_set_vexpand(across, TRUE), gtk_widget_set_hexpand(across, TRUE);
    root = across;
}

GtkWidget* Dock::book(const std::string&)
{
    GtkWidget* made = gtk_notebook_new();
    gtk_notebook_set_group_name(GTK_NOTEBOOK(made), TOGETHER);
    gtk_notebook_set_scrollable(GTK_NOTEBOOK(made), TRUE);
    gtk_notebook_set_show_border(GTK_NOTEBOOK(made), FALSE);
    gtk_widget_add_css_class(made, "m00nny-book");
    for (const char* signal : {"page-added", "page-removed"})
        g_signal_connect(made, signal, G_CALLBACK(+[](GtkNotebook* book, GtkWidget*, guint, Dock* self)
        {
            if (!gtk_notebook_get_n_pages(book)) gtk_notebook_set_show_tabs(book, FALSE);       // a row of no tabs has no height to be drawn in
            self->soon();
        }), this);
    g_signal_connect(made, "create-window", G_CALLBACK(+[](GtkNotebook*, GtkWidget* page, Dock* self) -> GtkNotebook*
    {
        GtkWidget* one = self->book("float");
        self->window_for(one, std::max(420, gtk_widget_get_width(page)), std::max(320, gtk_widget_get_height(page)));
        return GTK_NOTEBOOK(one);
    }), this);
    return made;
}

GtkWidget* Dock::window_for(GtkWidget* one, int width, int height)
{
    GtkWidget* made = gtk_window_new();
    gtk_window_set_default_size(GTK_WINDOW(made), width, height);
    if (window) gtk_window_set_title(GTK_WINDOW(made), gtk_window_get_title(window));
    gtk_window_set_child(GTK_WINDOW(made), one);
    floats.push_back(one);
    g_object_set_data(G_OBJECT(made), "book", one);
    g_signal_connect(made, "close-request", G_CALLBACK(+[](GtkWindow* w, Dock* self) -> gboolean      // what is in it goes back
    {
        GtkWidget* held = GTK_WIDGET(g_object_get_data(G_OBJECT(w), "book"));
        while (gtk_notebook_get_n_pages(GTK_NOTEBOOK(held))) self->place(name_of(gtk_notebook_get_nth_page(GTK_NOTEBOOK(held), 0)), "home");
        return TRUE;                            // settle() takes it down
    }), this);
    if (opened) opened(made);
    gtk_window_present(GTK_WINDOW(made));
    return made;
}

// the menu of a tab
void Dock::ask(GtkWidget* over)
{
    GtkWidget *popover = gtk_popover_new(), *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    for (const char* place : {"left", "middle", "right", "below", "float", "away"})
    {
        const auto word = words.find(place);
        GtkWidget* one = gtk_button_new_with_label(word == words.end() ? place : word->second.c_str());
        gtk_button_set_has_frame(GTK_BUTTON(one), FALSE);
        g_object_set_data_full(G_OBJECT(one), "pane", g_strdup(name_of(over)), g_free);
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
    gtk_widget_set_parent(popover, gtk_widget_get_ancestor(over, GTK_TYPE_NOTEBOOK));
    graphene_point_t at;
    const graphene_point_t from = GRAPHENE_POINT_INIT(8, 18);
    if (gtk_widget_compute_point(over, gtk_widget_get_parent(popover), &from, &at))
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
    g_signal_connect(click, "pressed", G_CALLBACK(+[](GtkGestureClick* g, int, double, double, Dock* self) { self->ask(gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(g))); }), this);
    gtk_widget_add_controller(label, GTK_EVENT_CONTROLLER(click));
    return label;
}

void Dock::add(const std::string& name, const std::string& title, GtkWidget* pane, const std::string& home)
{
    g_object_ref_sink(pane);
    g_object_set_data_full(G_OBJECT(pane), "pane", g_strdup(name.c_str()), g_free);
    panes[name] = {title, home, pane};
    order.push_back(name);
    const bool before = std::exchange(quiet, true);
    place(name, home);
    quiet = before;
}

GtkWidget* Dock::book_of(const std::string& name) const
{
    GtkWidget* at = gtk_widget_get_parent(panes.at(name).widget);
    while (at && !GTK_IS_NOTEBOOK(at)) at = gtk_widget_get_parent(at);
    return at;
}

std::string Dock::where(const std::string& name) const
{
    if (!panes.count(name)) return "";
    GtkWidget* at = book_of(name);
    if (!at) return "away";
    for (const auto& [place, one] : books) if (one == at) return place;
    return "float";
}

void Dock::place(const std::string& name, const std::string& to)
{
    const auto found = panes.find(name);
    if (found == panes.end()) return;
    const std::string goal = to == "home" ? found->second.home : to;
    if (goal != "float" && where(name) == goal) { if (!quiet) front(name); return; }
    GtkWidget *pane = found->second.widget, *old = book_of(name);
    const int width = gtk_widget_get_width(pane), height = gtk_widget_get_height(pane);
    if (old) gtk_notebook_remove_page(GTK_NOTEBOOK(old), gtk_notebook_page_num(GTK_NOTEBOOK(old), pane));
    if (goal == "away") return soon();
    GtkWidget* at;
    if (goal == "float") { at = book("float"); window_for(at, std::max(420, width), std::max(320, height)); }
    else at = books.count(goal) ? books.at(goal) : books.at("left");
    int before = 0;                             // as they were added, so that nothing changes places by being put away
    for (int i = 0; i < gtk_notebook_get_n_pages(GTK_NOTEBOOK(at)); i++)
        if (std::find(order.begin(), order.end(), name_of(gtk_notebook_get_nth_page(GTK_NOTEBOOK(at), i))) < std::find(order.begin(), order.end(), name)) before = i + 1;
    gtk_notebook_insert_page(GTK_NOTEBOOK(at), pane, tab(name), before);
    gtk_notebook_set_tab_reorderable(GTK_NOTEBOOK(at), pane, TRUE);
    gtk_notebook_set_tab_detachable(GTK_NOTEBOOK(at), pane, TRUE);
    gtk_notebook_set_current_page(GTK_NOTEBOOK(at), quiet ? 0 : before);
    settle();
    soon();
}

void Dock::front(const std::string& name)
{
    if (GtkWidget* at = panes.count(name) ? book_of(name) : nullptr) gtk_notebook_set_current_page(GTK_NOTEBOOK(at), gtk_notebook_page_num(GTK_NOTEBOOK(at), panes.at(name).widget));
}

void Dock::settle()
{
    for (const auto& [place, one] : books)
    {
        const int pages = gtk_notebook_get_n_pages(GTK_NOTEBOOK(one));
        gtk_widget_set_visible(one, pages > 0);
        gtk_notebook_set_show_tabs(GTK_NOTEBOOK(one), pages > 1 || (pages && place != "middle"));
    }
    gtk_widget_set_visible(stack, gtk_widget_get_visible(books["middle"]) || gtk_widget_get_visible(books["below"]));
}

void Dock::soon()
{
    if (!later) later = g_idle_add([](gpointer data) -> gboolean
    {
        Dock& self = *static_cast<Dock*>(data);
        self.later = 0;
        for (std::size_t i = self.floats.size(); i-- > 0;)
            if (GtkWidget* one = self.floats[i]; !gtk_notebook_get_n_pages(GTK_NOTEBOOK(one)))
            {
                self.floats.erase(self.floats.begin() + static_cast<long>(i));
                gtk_window_destroy(GTK_WINDOW(gtk_widget_get_root(one)));
            }
        self.settle();
        if (self.changed) self.changed();
        return G_SOURCE_REMOVE;
    }, this);
}

void Dock::sizes(int l, int r, int b)
{
    left = l, right = r, below = b;
    if (left > 0) gtk_paned_set_position(GTK_PANED(across), left);
    // the others are kept from the far side: it is known only once there is a window
    gtk_widget_add_tick_callback(root, [](GtkWidget*, GdkFrameClock*, gpointer data) -> gboolean
    {
        Dock& self = *static_cast<Dock*>(data);
        const int wide = gtk_widget_get_width(self.inner), high = gtk_widget_get_height(self.stack);
        if (wide <= 1) return G_SOURCE_CONTINUE;
        if (self.right > 0 && gtk_widget_get_visible(self.books["right"])) gtk_paned_set_position(GTK_PANED(self.inner), std::max(200, wide - self.right));
        if (self.below > 0 && gtk_widget_get_visible(self.books["below"])) gtk_paned_set_position(GTK_PANED(self.stack), std::max(150, high - self.below));
        return G_SOURCE_REMOVE;
    }, this, nullptr);
}

std::string Dock::layout() const
{
    std::ostringstream out;
    for (const std::string& name : order) out << name << '=' << where(name) << ';';
    const auto size = [](GtkWidget* one, bool wide, int usual) { return gtk_widget_get_visible(one) && gtk_widget_get_width(one) > 1 ? wide ? gtk_widget_get_width(one) : gtk_widget_get_height(one) : usual; };
    out << "#left=" << size(books.at("left"), true, left) << ";#right=" << size(books.at("right"), true, right) << ";#below=" << size(books.at("below"), false, below);
    if (window) out << ";#width=" << gtk_widget_get_width(GTK_WIDGET(window)) << ";#height=" << gtk_widget_get_height(GTK_WIDGET(window));
    return out.str();
}

void Dock::arrange(const std::string& layout)
{
    std::istringstream in(layout);
    std::map<std::string, int> numbers{{"#left", left}, {"#right", right}, {"#below", below}, {"#width", 0}, {"#height", 0}};
    const bool before = std::exchange(quiet, true);
    for (std::string one; std::getline(in, one, ';');)
    {
        const std::size_t at = one.find('=');
        if (at == std::string::npos) continue;
        const std::string name = one.substr(0, at), value = one.substr(at + 1);
        if (name[0] == '#') numbers[name] = std::atoi(value.c_str());
        else place(name, value);
    }
    quiet = before;
    if (window && numbers["#width"] > 300 && numbers["#height"] > 200) gtk_window_set_default_size(window, numbers["#width"], numbers["#height"]);
    sizes(numbers["#left"], numbers["#right"], numbers["#below"]);
}

void Dock::owner(GtkWindow* of, const std::map<std::string, std::string>& all) { window = of, words = all; }

void Dock::dispose()
{
    if (later) g_source_remove(std::exchange(later, 0));
    changed = nullptr, opened = nullptr;
    for (GtkWidget* one : std::exchange(floats, {})) gtk_window_destroy(GTK_WINDOW(gtk_widget_get_root(one)));
    if (later) g_source_remove(std::exchange(later, 0));
    for (auto& [name, pane] : panes) g_object_unref(pane.widget);
    panes.clear();
}

// ── menus ──

GMenu* Menus::menu_of(const std::vector<MenuItem>& all)
{
    GMenu *menu = g_menu_new(), *section = g_menu_new();
    for (const MenuItem& one : all)
    {
        if (one.line)
        {
            g_menu_append_section(menu, nullptr, G_MENU_MODEL(section));
            g_object_unref(section);
            section = g_menu_new();
            continue;
        }
        if (!one.children.empty())
        {
            GMenu* under = menu_of(one.children);
            g_menu_append_submenu(section, one.label.c_str(), G_MENU_MODEL(under));
            g_object_unref(under);
            continue;
        }
        const std::string action = "m" + std::to_string(names.size());
        names[one.id] = action;
        GSimpleAction* made = one.state < 0 ? g_simple_action_new(action.c_str(), nullptr) : g_simple_action_new_stateful(action.c_str(), nullptr, g_variant_new_boolean(one.state > 0));
        g_object_set_data_full(G_OBJECT(made), "id", g_strdup(one.id.c_str()), g_free);
        g_signal_connect(made, "activate", G_CALLBACK(+[](GSimpleAction* a, GVariant*, Menus* self)
            { if (self->chosen) self->chosen(std::string(static_cast<const char*>(g_object_get_data(G_OBJECT(a), "id")))); }), this);
        g_action_map_add_action(G_ACTION_MAP(group), G_ACTION(made));
        g_object_unref(made);
        GMenuItem* item = g_menu_item_new(one.label.c_str(), ("desk." + action).c_str());
        const bool written = !one.keys.empty() && one.keys[0] == '~';
        std::string keys = written ? one.keys.substr(1) : one.keys;
        guint key = 0;
        GdkModifierType with{};
        if (!keys.empty() && gtk_accelerator_parse(keys.c_str(), &key, &with))
            shorts.push_back({gdk_keyval_to_lower(key), (with & GDK_SHIFT_MASK) != 0, (with & GDK_ALT_MASK) != 0, commands(with), written, one.id});
#ifdef __APPLE__
        if (const std::size_t at = keys.find("<Control>"); at != std::string::npos) keys.replace(at, 9, "<Meta>");      // reads as Command
#endif
        if (!keys.empty()) g_menu_item_set_attribute(item, "accel", "s", keys.c_str());
        g_menu_append_item(section, item);
        g_object_unref(item);
    }
    g_menu_append_section(menu, nullptr, G_MENU_MODEL(section));
    g_object_unref(section);
    return menu;
}

void Menus::set(GtkWidget* of, const std::vector<MenuItem>& all)
{
    window = of;
    names.clear(), shorts.clear();
    GSimpleActionGroup* before = std::exchange(group, g_simple_action_group_new());
    gtk_widget_insert_action_group(window, "desk", G_ACTION_GROUP(group));
    if (before) g_object_unref(before);
    GMenu* top = g_menu_new();
    for (const MenuItem& one : all)
    {
        GMenu* under = menu_of(one.children);
        g_menu_append_submenu(top, one.label.c_str(), G_MENU_MODEL(under));
        g_object_unref(under);
    }
    gtk_popover_menu_bar_set_menu_model(GTK_POPOVER_MENU_BAR(bar), G_MENU_MODEL(top));
    g_object_unref(top);
}

/* Before anything in the window has them: a key is known by what is printed on it, whatever script the keyboard is set to, and Command is as
   good as Ctrl. Those that GTK's own text knows ("written") are left to it unless the letter was another. */
bool Menus::pressed(GtkWidget* at, guint pressed, guint code, GdkModifierType held)
{
    guint key = gdk_keyval_to_lower(latin(pressed, code));
    if (key == GDK_KEY_equal || key == GDK_KEY_KP_Add) key = GDK_KEY_plus;          // the same key
    if (key == GDK_KEY_KP_Subtract) key = GDK_KEY_minus;
    const bool letter = key >= 'a' && key <= 'z';
    for (const Short& one : shorts)
    {
        if (one.key != key || one.held != commands(held) || one.alt != ((held & GDK_ALT_MASK) != 0) || (letter && one.shift != ((held & GDK_SHIFT_MASK) != 0))) continue;
        if (one.written && (key == gdk_keyval_to_lower(pressed) || !GTK_IS_TEXT_VIEW(gtk_window_get_focus(GTK_WINDOW(at))))) return false;
        if (chosen) chosen(std::string(one.id));
        return true;
    }
    return false;
}

void Menus::listen(GtkWidget* one)
{
    GtkEventController* keys = gtk_event_controller_key_new();
    gtk_event_controller_set_propagation_phase(keys, GTK_PHASE_CAPTURE);
    g_signal_connect(keys, "key-pressed", G_CALLBACK(+[](GtkEventControllerKey* k, guint key, guint code, GdkModifierType held, Menus* self) -> gboolean
        { return self->pressed(gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(k)), key, code, held); }), this);
    gtk_widget_add_controller(one, keys);
}

void Menus::tick(const std::string& id, bool on)
{
    const auto found = names.find(id);
    if (found == names.end() || !group) return;
    GAction* action = g_action_map_lookup_action(G_ACTION_MAP(group), found->second.c_str());
    if (action && g_action_get_state_type(action)) g_simple_action_set_state(G_SIMPLE_ACTION(action), g_variant_new_boolean(on));
}

void Menus::dispose()
{
    chosen = nullptr;
    if (group) g_object_unref(std::exchange(group, nullptr));
    window = nullptr, bar = nullptr, shorts.clear();
}

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
