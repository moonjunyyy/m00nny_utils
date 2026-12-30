#ifndef LIBM00NNY_GUI_OUTLINE_H
#define LIBM00NNY_GUI_OUTLINE_H

#ifdef LIBM00NNY_GTK
#include <gtk/gtk.h>

#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "window.h"

namespace m00nny::gui {

/* What a simulation is made of, as a tree, and under it the settings of what is chosen in it. The program says what is in both; the user's choice, and
   what is written in a field, are told: "node" (id), "add" (what), "remove" (id), "field" (its name, a line's end, what it is now). */
class Outline
{
public:
    std::function<void(const std::string&, const std::string&)> told;
    GtkWidget *tree = nullptr, *settings = nullptr;     // two panes

    Outline();
    void nodes(const std::vector<Node>& all, const std::string& chosen);
    void form(const std::string& title, const std::string& text, const std::vector<Setting>& all);
    void dispose() { told = nullptr; }

private:
    struct Row { Node node; GtkWidget *row = nullptr, *note = nullptr, *mark = nullptr; };
    struct Held { Setting setting; std::vector<GtkWidget*> widgets; std::vector<std::string> values; GtkWidget* line = nullptr; };
    GtkWidget *list = nullptr, *page = nullptr, *head = nullptr, *text = nullptr, *grid = nullptr, *bar = nullptr;
    std::vector<Row> rows;
    std::set<std::string> folded;
    std::string chosen, signature;
    std::vector<Held> held;
    bool quiet = false;

    void show();                                        // what is folded away is not seen
    void add_menu(GtkWidget* row, const Node& node);
    void commit(std::size_t which, std::size_t part);
    void fill(Held& one);
    GtkWidget* entry(std::size_t which, std::size_t part, int width);
};

/* Lines that are added at the end, each with the time of day. */
class Log
{
public:
    GtkWidget* widget = nullptr;
    Log();
    void add(const std::string& line, bool wrong);
    void clear();

private:
    GtkWidget* view = nullptr;
    int count = 0;
};

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
#endif // LIBM00NNY_GUI_OUTLINE_H
