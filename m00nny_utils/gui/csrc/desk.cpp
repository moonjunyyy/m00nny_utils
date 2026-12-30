#include "desk.h"
#include "platform.h"

#ifdef LIBM00NNY_GTK
#include <algorithm>
#include <memory>
#include <sstream>

namespace m00nny::gui {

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
