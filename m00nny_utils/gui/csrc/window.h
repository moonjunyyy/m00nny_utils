#ifndef LIBM00NNY_GUI_WINDOW_H
#define LIBM00NNY_GUI_WINDOW_H

#include <array>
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
    enum Kind { SWITCH, CHOICE, INTEGER, REAL, TEXT, LINES, BUTTON };    // LINES: a text of several; BUTTON: told as true
    std::string name, label, help;
    Kind kind = TEXT;
    Value value;
    std::optional<double> low, high;    // with both, a number is a slider; else a spin button
    double step = 0.0;                  // 0: 1 for an integer, 0.01 for a real
    std::vector<std::string> choices;
    bool log = false;                   // a slider whose equal steps are equal factors; low is above 0
    bool tiles = false;                 // a choice as buttons with glyphs, in place of a list
    bool more = false;                  // folded away under the others
    bool glyph = false;                 // a small picture beside it (Window::glyph)
    std::string unit;                   // after the number
    std::string group;                  // the step it belongs to (Group), or "bar": over the picture
};

/* A step of the way from what stands there to what is seen. With steps the panel is on the left: the list of them, each with what
   it is set to, and under it the settings of the one that is chosen. */
struct Group
{
    std::string name, title, text;      // text: a sentence over its settings
};

/* A line, or a filled shape, of a small picture: x, y, x, y .. in 0 .. 1, y upward. */
struct Stroke
{
    std::vector<float> points;
    float width = 1.5f;                 // pixels
    bool fill = false;
    std::optional<Color> color;         // else that of the letters
};

/* What the colours of the field mean: a title over it, and words at the ends of the bar that carries the numbers. */
struct Legend
{
    std::string title, low, middle, high, unit;
};

/* Where the field lies, for a ruler along its edges and for what is drawn on it. */
struct Span
{
    double x0 = 0, x1 = 1, y0 = 0, y1 = 1;
    bool ruler = false;
    std::string unit;                   // of the ruler
    double per = 1;                     // so many of the unit are a length of 1
};

using Segment = std::array<float, 5>;       // from x, y to x, y in the field's span, and how dark (0 .. 1)

struct Label
{
    double x = 0, y = 0;                    // its middle, in the field's span
    std::string text;
};

struct WindowOptions
{
    std::string title, x_label, y_label;
    int width = 1180, height = 860, panel = 0;      // panel: how wide the steps are at first; 0: as usual
    std::vector<Control> controls;
    std::vector<Group> groups;          // in their order; none: one panel on the right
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
    // the button is pressed on the field ("begin"), moved ("move"), let go ("end"): where, in the field's span
    std::function<void(const std::string&, double, double)> on_point;
    std::function<void(const std::string&)> on_file;    // the path of a file dropped on the window, or chosen by ask_file
    // a key on the field ("key", such as "ctrl+shift+z", 0), or the user's cursor on another line of a text ("cursor", its control, the line)
    std::function<bool(const std::string&, const std::string&, long)> on_event;     // true: it was for something
    std::function<bool()> on_beat;                      // five times a second; false ends `run`

    void run();                                         // until the window is closed or `quit`
    void quit();

    void field(std::shared_ptr<const FieldImage> image);
    void magnitude(bool on);
    void scale(double value);                           // that takes the end of the palette; 0: each field's own
    void legend(Legend legend);
    void span(Span span);
    void segments(std::vector<Segment> segments);       // drawn over the field
    void labels(std::vector<Label> labels);             // words on the field
    void glyph(const std::string& name, int choice, std::vector<Stroke> strokes);   // of a control (-1), or of one of its choices
    void mark(const std::string& name, long first, long last);     // lines of a text that stand out, and are brought to sight; first < 0: none
    std::string text(const std::string& name) const;    // of a text control, as it reads now; by the window's thread
    std::string held() const;                           // "shift", "ctrl", "alt": the keys held at the last press or move of the button; by the window's thread
    void ask_file(std::string title);
    void turning(double seconds);                       // of one turn of the field's phase; 0 holds it still
    void curves(std::vector<Curve> curves);
    void marker(std::optional<double> x);
    void status(std::string text);
    void set(const std::string& name, Value value, bool tell);   // tell: on_change hears of it, as of the user's own
    void show_only(std::vector<std::string> names);
    void summary(const std::string& group, std::string text);    // what a step is set to, under its title
    void axes(std::string x_label, std::string y_label);        // of the curves
    void step(const std::string& group);                // chooses a step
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
