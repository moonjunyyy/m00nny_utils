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

/* Something of a menu: told as on_event("menu", id, 0). keys: "<Control>s" is heard wherever the focus is; after a '~' it is only
   written there, for what the text or the field hears by itself. state: -1 none, else whether it is ticked. */
struct MenuItem
{
    std::string id, label, keys;
    int state = -1;
    bool line = false;                  // a line between others
    std::vector<MenuItem> children;
};

/* A button over everything, or (without a name) a gap. */
struct ToolButton
{
    std::string id, label, help;
    std::vector<Stroke> strokes;
};

struct ActionButton { std::string id, label; bool on = false; };    // of something that moves when it is told to

struct Problem { long line = 0; std::string text; };                // of a script
struct Offer { std::string label, insert, what, detail; };          // that may stand where the cursor is; in insert, \u2039..\u203a is to be filled in
struct Part { std::string title, path, note; bool on = true, here = false; };       // of a script, or a file beside it

/* Of the tree of what a simulation is made of (Outline). add: what the button on it offers, told as on_event("add", what, 0). */
struct Node
{
    std::string id, title, note;
    int depth = 0;
    bool wrong = false;
    std::vector<std::pair<std::string, std::string>> add;
};

/* A setting of what is chosen in the tree. kind: number, text, choice, switch, said (to be read), section, button. Of several parts (such as from, to), value
   has a line for each, and words what stands before each; words of a choice are what its choices are called. usual: what counts where nothing is written. */
struct Setting
{
    std::string name, label, kind, value, usual, unit, help;
    std::vector<std::string> choices, words;
};

struct WindowOptions
{
    std::string title, x_label, y_label;
    int width = 1180, height = 860, panel = 0;      // panel: how wide the steps are at first; 0: as usual
    std::vector<Control> controls;
    std::vector<Group> groups;          // in their order; none: one panel on the right
    bool outline = false;               // of a desk: "settings" is a tree and the settings of what is chosen in it (tree, form); there is a "log" too
    bool desk = false;                  // with menus, and panes that can be put elsewhere: "script", "settings", "picture", "curves"
    std::vector<std::pair<std::string, std::string>> panes;     // what these are called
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
    void fault(std::string text);                       // beside the status, and it stays: something of the program is broken
    void set(const std::string& name, Value value, bool tell);   // tell: on_change hears of it, as of the user's own
    void show_only(std::vector<std::string> names);
    void summary(const std::string& group, std::string text);    // what a step is set to, under its title
    void axes(std::string x_label, std::string y_label);        // of the curves
    void step(const std::string& group);                // chooses a step
    void save(std::string path);                        // the window as it looks, as a PNG

    // of a desk
    void tree(std::vector<Node> all, std::string chosen);           // on_event("node", id), ("add", what), ("remove", id)
    void form(std::string title, std::string text, std::vector<Setting> all);   // on_event("field", name and, a line each, what its parts are now)
    void log(std::string line, bool wrong);
    // a window beside it with pages (its nodes) and the form of the one that is chosen: on_event("sheet node", id), ("sheet field", as of form); open: else only where it is open
    void sheet(std::string title, std::vector<Node> pages, std::string chosen, std::string head, std::string text, std::vector<Setting> all, bool open);
    void menus(std::vector<MenuItem> all);
    void tick(const std::string& id, bool on);          // of a menu
    void tools(std::vector<ToolButton> all);
    void actions(std::vector<ActionButton> all);        // over the picture; on_event("action", id, 0)
    void arrange(std::string layout);                   // as layout() gave it; what it does not name stays
    std::string layout() const;                         // where the panes are and how large; by the window's thread
    void palette(std::vector<float> colors);            // of the field, r g b of 9 places from low to high; none: those of the theme
    void look(bool dark, std::string face, std::string script_face);        // of all windows; a face that is empty: what this system has
    void letters(bool words, double size);               // names under the glyphs; how large the script is written, in points
    void ask(std::string kind, std::string title, std::string start);       // "save" or "folder": on_event(kind, path, 0); "face" or "script face": (kind, its name, 0)
    void question(std::string id, std::string text, std::string detail, std::vector<std::string> answers);      // on_event("answer", id, which)

    // of its script, which has files (Editor)
    void open(std::string key, std::string title, std::string text);
    void close(std::string key);
    void show(std::string key);
    void title(std::string key, std::string title, bool changed, bool main);    // main: `text` and `set` are of this one
    std::string read(const std::string& key) const;     // by the window's thread
    std::string shown() const;                          // by the window's thread
    void write_file(std::string key, std::string text);
    void problems(std::string key, std::vector<Problem> all);
    void offer(long from, std::vector<Offer> all);
    void hint(std::string markup, std::string wrong);
    void words(std::vector<std::string> all);
    void parts(std::vector<Part> all);
    void files(std::vector<Part> all);
    void side(bool on);
    void point(std::string key, long line, long column);
    void act(std::string what);                         // Editor::act
    void say(std::vector<std::pair<std::string, std::string>> texts);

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
