#ifndef LIBM00NNY_GUI_EDITOR_H
#define LIBM00NNY_GUI_EDITOR_H

#ifdef LIBM00NNY_GTK
#include <gtk/gtk.h>

#include <functional>
#include <map>
#include <mutex>
#include <memory>
#include <string>
#include <vector>

#include "vim.h"
#include "window.h"

namespace m00nny::gui {

/* An editor of scripts: files as tabs, each with its own way back; the numbers of the lines; what may stand where the cursor is, and what
   it means; lines that are wrong; parts that begin with "# %%" and are folded, and beside it the list of the files and of the parts.
   It knows the text, and asks its owner (tell) about what the text means. */
class Editor
{
public:
    // "typed" and "caret" (the file, the place in characters), "edited" (the file, when it has been still a moment), "cursor" (the file, the
    // line), "tab", "close" and "path" (a file), "part" (what is done, which): true where someone cared
    std::function<bool(const std::string&, const std::string&, long)> tell;
    std::function<void()> take;                         // Ctrl+Enter

    explicit Editor(const std::string& text);
    ~Editor();
    Editor(const Editor&) = delete;
    Editor& operator=(const Editor&) = delete;

    GtkWidget* widget() const { return root; }
    GtkWidget* view() const { return text_view; }

    void open(const std::string& key, const std::string& title, const std::string& text);
    void close(const std::string& key);
    void show(const std::string& key);
    void title(const std::string& key, const std::string& title, bool changed, bool main);
    const std::string& main() const { return main_key; }
    const std::string& shown() const { return shown_key; }
    std::string read(const std::string& key) const;
    void write(const std::string& key, const std::string& text);    // as a change that can be gone back from; what is alike stays
    void mark(const std::string& key, long first, long last);
    void problems(const std::string& key, std::vector<Problem> all);
    void go(const std::string& key, long line, long column);
    void offer(long from, std::vector<Offer> all);
    void hint(const std::string& markup, const std::string& wrong);
    void words(const std::vector<std::string>& all);                // that are coloured as known
    void parts(const std::vector<Part>& all);
    void files(const std::vector<Part>& all);
    void say(const std::map<std::string, std::string>& texts);
    void side(bool on);
    bool act(const std::string& what);                  // undo, redo, cut, copy, paste, all, comment, find, copy_line, fold, unfold
    void dye();                                         // the colours of the theme
    void dispose();                                     // before its window goes

private:
    struct Document
    {
        GtkTextBuffer* buffer = nullptr;
        std::string title;
        bool changed = false;
        long line = -1;
        std::vector<Problem> wrong;
        double scroll = 0;
    };
    GtkWidget *root = nullptr, *text_view = nullptr, *scroll = nullptr, *tabs = nullptr, *gutter = nullptr, *hint_label = nullptr, *wrong_label = nullptr, *side_box = nullptr;
    GtkWidget *file_list = nullptr, *part_list = nullptr, *popover = nullptr, *offers = nullptr, *detail = nullptr;
    GtkWidget *find_bar = nullptr, *find_entry = nullptr, *put_entry = nullptr, *find_count = nullptr, *mode_label = nullptr;
    Vim vim;
    std::map<std::string, GtkWidget*> named;            // labels and buttons whose words the owner gives
    std::map<std::string, std::string> texts;
    std::map<std::string, Document> documents;
    mutable std::mutex copies_mutex;
    std::map<std::string, std::string> copies;      // what the documents read: for whoever is not on the thread of the window
    std::vector<std::string> order, known;
    std::string main_key, shown_key;
    std::vector<Offer> offered;
    long offered_from = 0;
    std::vector<std::pair<GtkTextMark*, GtkTextMark*>> fields;      // of what was put in, that are still to be filled
    guint soon = 0, still = 0;
    bool typed = false, quiet = false;

    GtkTextBuffer* buffer() const { return documents.at(shown_key).buffer; }
    Document* of(const std::string& key);
    void build();
    GtkWidget* build_side();
    GtkWidget* build_find();
    void build_offers();
    void draw_tabs();
    static void dye(GtkTextBuffer* b);
    void draw_gutter(cairo_t* cr, int width);
    void fill(GtkWidget* list, const std::vector<Part>& all, bool switches);
    gboolean key(guint key, GdkModifierType held);
    void moved(bool wrote);
    void choose(int which);
    void accept();
    void close_offers();
    void clear_fields();
    bool next_field();
    void put_in(long from, const std::string& text);
    void each_line(const std::function<void(GtkTextIter*)>& act);
    void indent(bool line);
    void comment();
    void shift(bool in);
    void find(bool back, bool again);
    void replace(bool all);
    void fold(int line, int to);                        // to: -1 the other way, 0 open, 1 folded
    static void paint(GtkTextBuffer* buffer, Editor* editor);
};

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
#endif // LIBM00NNY_GUI_EDITOR_H
