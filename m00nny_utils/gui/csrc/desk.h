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

/* Panes, each with its name, that lie side by side or behind each other: at the left, in the middle, at the right, below, or in a window of
   their own. The user draws a tab from one place to another, or puts it there by the menu of the tab. */
class Dock
{
public:
    std::function<void()> changed;                      // by the user
    std::function<void(GtkWidget*)> opened;             // a window of its own for a pane

    Dock();
    void add(const std::string& name, const std::string& title, GtkWidget* pane, const std::string& home);
    void place(const std::string& name, const std::string& where);      // left, middle, right, below, float, away, or home
    void front(const std::string& name);
    std::string where(const std::string& name) const;
    std::string layout() const;
    void arrange(const std::string& layout);
    void sizes(int left, int right, int below);
    GtkWidget* widget() const { return root; }
    void owner(GtkWindow* window, const std::map<std::string, std::string>& words);
    void dispose();

private:
    struct Pane { std::string title, home; GtkWidget *widget = nullptr; };
    std::map<std::string, Pane> panes;
    std::vector<std::string> order;
    std::map<std::string, GtkWidget*> books;            // the places that are always there
    std::vector<GtkWidget*> floats;                     // the notebooks of the windows
    GtkWidget *root = nullptr, *across = nullptr, *inner = nullptr, *stack = nullptr;
    GtkWindow* window = nullptr;
    std::map<std::string, std::string> words;
    int left = 0, right = 0, below = 0;
    guint later = 0;
    bool quiet = false;

    GtkWidget* book(const std::string& place);
    GtkWidget* book_of(const std::string& name) const;
    GtkWidget* window_for(GtkWidget* book, int width, int height);
    GtkWidget* tab(const std::string& name);
    void ask(GtkWidget* tab);
    void settle();                                      // hides what is empty
    void soon();
};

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
