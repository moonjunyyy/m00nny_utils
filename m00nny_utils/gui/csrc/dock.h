#ifndef LIBM00NNY_GUI_DOCK_H
#define LIBM00NNY_GUI_DOCK_H

#ifdef LIBM00NNY_GTK
#include <gtk/gtk.h>

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace m00nny::gui {

/* Panes, each with its name. They share the window as the user likes: beside or over each other, any number of times (a pane is drawn by its title to a side of another
one), behind each other (drawn onto its middle), as a window within the window that lies over the rest and is moved and stretched, or as a window of its own.

A layout is text: "script=right;picture=middle;..;#tree=<..>;#subs=<..>". In the tree H(a,b) is a beside b and V(a,b) a over b, each with the share of the first:
H0.25(V0.5(model,settings),picture+curves); names with + between lie behind each other. */
class Dock
{
public:
    std::function<void()> changed;                      // by the user
    std::function<void(GtkWidget*)> opened;             // a window of its own for a pane

    Dock();
    void add(const std::string& name, const std::string& title, GtkWidget* pane, const std::string& home);
    /* left, right, below, above: along that side of everything; middle: behind the picture; sub: a window within the window; float: one of its own; away; home: where it was
       docked before that. */
    void place(const std::string& name, const std::string& where);
    void beside(const std::string& name, const std::string& other, const std::string& side);    // side: left, right, above, below, or behind
    void front(const std::string& name);
    std::string where(const std::string& name) const;
    std::string layout() const;
    void arrange(const std::string& layout);
    void usual(const std::string& tree) { first = tree; }
    GtkWidget* widget() const { return over; }
    void owner(GtkWindow* window, const std::map<std::string, std::string>& words);
    void dispose();

private:
    struct Last { std::vector<std::string> by; std::string side; double share = 0.3; };     // where it was docked: at that side of those
    struct Pane { std::string title, home; GtkWidget *widget = nullptr; Last last{}; };
    std::map<std::string, Pane> panes;
    std::vector<std::string> order;
    std::vector<GtkWidget*> books;                      // every notebook, wherever it is
    GtkWidget *over = nullptr, *holder = nullptr;       // the windows within lie over what is in the holder: a tree of GtkPaned with notebooks at its ends
    GtkWindow* window = nullptr;
    std::map<std::string, std::string> words;
    std::string first;
    guint later = 0;
    bool quiet = false, taken_down = false;

    GtkWidget* book();
    GtkWidget* book_of(const std::string& name) const;
    std::string kind_of(GtkWidget* book) const;         // docked, sub, float
    GtkWidget* window_for(GtkWidget* book, int width, int height);
    GtkWidget* sub_for(GtkWidget* book, int x, int y, int width, int height);
    void sub_moved(GtkWidget* sub, int x, int y);
    void put(const std::string& name, GtkWidget* book);
    void take(const std::string& name);
    void remember(const std::string& name);
    bool back(const std::string& name);                 // to where it was docked last; false: there is no such place
    void split(GtkWidget* at, const std::string& side, GtkWidget* book, double share);
    void swap(GtkWidget* old, GtkWidget* with);         // in the tree; with: null, nothing comes in its place
    GtkWidget* trunk() const { return gtk_widget_get_first_child(holder); }
    GtkWidget* read(const std::string& tree, std::size_t& at, std::vector<std::string>& found);
    std::string write(GtkWidget* one) const;
    void share_of(GtkWidget* paned, double share);
    GtkWidget* tab(const std::string& name);
    void ask(GtkWidget* over, const std::string& name);
    void clean();                                       // takes down what is empty
    void soon();
};

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
#endif // LIBM00NNY_GUI_DOCK_H
