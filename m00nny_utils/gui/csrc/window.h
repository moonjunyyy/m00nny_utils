#ifndef LIBM00NNY_GUI_WINDOW_H
#define LIBM00NNY_GUI_WINDOW_H

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "curves.h"
#include "field.h"

namespace m00nny::gui {

// of a control: a switch, an integer or the index of a choice, a real number, a text
using Value = std::variant<bool, long, double, std::string>;
using Changes = std::vector<std::pair<std::string, Value>>;

struct Control
{
    enum Kind { SWITCH, CHOICE, INTEGER, REAL, TEXT };
    std::string name, label, help;
    Kind kind = TEXT;
    Value value;
    std::optional<double> low, high;    // with both, a number is a slider; else a spin button
    double step = 0.0;                  // 0: 1 for an integer, 0.01 for a real
    std::vector<std::string> choices;
};

struct WindowOptions
{
    std::string title, x_label, y_label;
    int width = 1180, height = 860;
    std::vector<Control> controls;
};

/*
A GTK 4 window: a field, curves under it whose axis can be pointed at, a line of status, and a panel of controls.

It is made and run by one thread (on macOS, the main one). Every other method may be called from any thread: it is done
by the window's own thread, in the order called. What a worker's request asks for is left out once a newer request of
the same worker has come.
*/
class Window
{
public:
    explicit Window(WindowOptions options);     // throws when there is no display, or no GTK in this build
    ~Window();
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    // called by the window's thread
    std::function<void(const Changes&)> on_change;      // what the user set, a moment's changes together
    std::function<void(double)> on_pick;                // the x under the pointer, on a click or a drag
    std::function<bool()> on_beat;                      // five times a second; false ends `run`

    void run();                                         // until the window is closed or `quit`
    void quit();

    void field(std::shared_ptr<const FieldImage> image);
    void magnitude(bool on);
    void turning(double seconds);                       // of one turn of the field's phase; 0 holds it still
    void curves(std::vector<Curve> curves);
    void marker(std::optional<double> x);
    void status(std::string text);
    void set(const std::string& name, Value value, bool tell);   // tell: on_change hears of it, as of the user's own
    void show_only(std::vector<std::string> names);
    void save(std::string path);                        // the window as it looks, as a PNG

    void submit(const std::string& worker, std::function<void()> work);
    static bool cancelled();                            // inside a worker's request: has a newer one come?

    std::string status() const;                         // the line as it reads now
    std::string trouble() const;                        // what keeps something from being drawn

private:
    struct State;
    std::shared_ptr<State> state;
};

} // namespace m00nny::gui
#endif // LIBM00NNY_GUI_WINDOW_H
