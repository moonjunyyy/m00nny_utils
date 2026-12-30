#ifndef LIBM00NNY_GUI_DESK_H
#define LIBM00NNY_GUI_DESK_H

#ifdef LIBM00NNY_GTK
#include <gtk/gtk.h>

#include <array>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "window.h"

namespace m00nny::gui {

/* The menus over a window, and the keys that stand for what is in them. */
class Menus
{
public:
    std::function<void(const std::string&)> chosen;
    GtkWidget* bar = nullptr;

    void set(GtkWidget* window, const std::vector<MenuItem>& all);
    void listen(GtkWidget* window);                     // the keys count in this window too
    void tick(const std::string& id, bool on);
    void dispose();

private:
    GSimpleActionGroup* group = nullptr;
    struct Short { guint key; bool shift, alt, held, written; std::string id; };
    std::vector<Short> shorts;
    bool pressed(GtkWidget* window, guint key, guint code, GdkModifierType held);
    GtkWidget* window = nullptr;
    std::map<std::string, std::string> names;           // of an item, its action
    GMenu* menu_of(const std::vector<MenuItem>& all);
};

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
#endif // LIBM00NNY_GUI_DESK_H
