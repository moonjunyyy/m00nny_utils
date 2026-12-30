#ifndef LIBM00NNY_GUI_VIM_H
#define LIBM00NNY_GUI_VIM_H

#ifdef LIBM00NNY_GTK
#include <gtk/gtk.h>

#include <functional>
#include <map>
#include <string>

namespace m00nny::gui {

/* The keys of vim on a text: normal, insert, visual and line-wise visual mode; counts; the motions h j k l w b e 0 ^ $ gg G f t ; , % { }; the operators
   d c y > < gc with motions, doubled, and with iw aw i( a( i" and their like; x s r J ~ p P u Ctrl+R . / n N * and a few commands after a colon. */
class Vim
{
public:
    std::function<void(const std::string&)> act;        // undo, redo, comment, or ":" and a command that is not of the text
    std::function<void(const std::string&)> say;        // the mode, or what is being written after : and /

    bool on() const { return is_on; }
    bool latin() const { return is_on && mode != INSERT && !asked; }     // a key is a command, whatever alphabet it is set to
    void turn(GtkTextView* view, bool on);
    void again(GtkTextView* view);                      // another text is in the view
    bool key(GtkTextView* view, guint key, GdkModifierType held);       // true: it was for this

private:
    using Text = std::u32string;
    enum Mode { NORMAL, INSERT, VISUAL, LINES };
    struct Reach { long to = 0; bool lines = false, with = false, fine = false; long from = -1; };      // from: of what is round the cursor, else the cursor
    enum Read { MORE, BAD, DONE };

    bool is_on = false, replaying = false, whole = false;       // whole: what is kept is of lines
    Mode mode = NORMAL;
    Text typed, last, kept, line, sought;               // line: after : or /
    char32_t asked = 0, find_way = 0, find_what = 0;
    long want = -1, anchor = 0, begun = -1;
    bool ended = false;                                 // j and k stay at the ends of lines

    static Text text(GtkTextBuffer* b);
    static long cursor(GtkTextBuffer* b);
    static void put(GtkTextBuffer* b, long at, const Text& what);
    static void cut(GtkTextBuffer* b, long from, long to);
    void go(GtkTextView* view, long to);
    void enter(GtkTextView* view, Mode next);
    void tell();
    Read run(GtkTextView* view, const Text& all);
    Reach reach(const Text& t, long at, const Text& keys, std::size_t& i, long count, bool counted, bool working);
    Reach round(const Text& t, long at, char32_t kind, bool around) const;
    void work(GtkTextView* view, char32_t what, long from, long to, bool lines);
    bool seek(GtkTextView* view, bool forward, long count);
    void command(GtkTextView* view, const Text& what);
    void leave_insert(GtkTextView* view);
    Text last_insert;
};

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
#endif // LIBM00NNY_GUI_VIM_H
