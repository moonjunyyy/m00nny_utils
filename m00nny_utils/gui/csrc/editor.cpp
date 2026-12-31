#include "editor.h"
#include "platform.h"
#include "theme.h"

#ifdef LIBM00NNY_GTK
#include <algorithm>
#include <cmath>
#include <cstring>

namespace m00nny::gui {

namespace {

constexpr int SOON = 15, STILL = 350, GUTTER = 48;      // milliseconds; pixels
constexpr const char *FIELD_IN = "\u2039", *FIELD_OUT = "\u203a";       // round what is to be filled in of a text that is put in

struct Free { void operator()(void* p) const { g_free(p); } };
using Held = std::unique_ptr<char, Free>;

const struct { const char *name, *color, *on_dark; } KINDS[] = {{"comment", "#7a7f87", "#7f8691"}, {"quoted", "#2f7d4f", "#98c379"}, {"number", "#a3472c", "#e0966b"}, {"word", "#2a5da8", "#7ab0f5"}, {"known", "#7a3e9d", "#cf9ae8"}};

std::string between(GtkTextBuffer* b, const GtkTextIter* from, const GtkTextIter* to)
{
    return Held(gtk_text_buffer_get_text(b, from, to, TRUE)).get();
}

std::string all_of(GtkTextBuffer* b)
{
    GtkTextIter first, last;
    gtk_text_buffer_get_bounds(b, &first, &last);
    return between(b, &first, &last);
}

std::string line_at(GtkTextBuffer* b, int line)
{
    GtkTextIter from, to;
    gtk_text_buffer_get_iter_at_line(b, &from, line);
    to = from;
    if (!gtk_text_iter_ends_line(&to)) gtk_text_iter_forward_to_line_end(&to);
    return between(b, &from, &to);
}

bool heads(const std::string& line)     // a part begins here
{
    return line.rfind("# %%", 0) == 0 || line.rfind("#%%", 0) == 0;
}

GtkTextIter cursor(GtkTextBuffer* b)
{
    GtkTextIter at;
    gtk_text_buffer_get_iter_at_mark(b, &at, gtk_text_buffer_get_insert(b));
    return at;
}

GtkWidget* flat(const char* label, const char* tip = nullptr)
{
    GtkWidget* button = gtk_button_new_with_label(label);
    gtk_button_set_has_frame(GTK_BUTTON(button), FALSE);
    gtk_widget_add_css_class(button, "m00nny-small");
    gtk_widget_set_focus_on_click(button, FALSE);
    if (tip) gtk_widget_set_tooltip_text(button, tip);
    return button;
}

void empty(GtkWidget* box)
{
    while (GtkWidget* child = gtk_widget_get_first_child(box)) gtk_box_remove(GTK_BOX(box), child);
}

void bare(GtkWidget* list)              // gtk_list_box_remove_all is of GTK 4.12
{
    while (GtkListBoxRow* row = gtk_list_box_get_row_at_index(GTK_LIST_BOX(list), 0)) gtk_list_box_remove(GTK_LIST_BOX(list), GTK_WIDGET(row));
}

} // namespace

Editor::Editor(const std::string& text)
{
    build();
    open("", "", text);
    main_key = "";
    show("");
}

Editor::~Editor()
{
    dispose();
    for (auto& [key, one] : documents) g_object_unref(one.buffer);
}

void Editor::dispose()
{
    if (soon) g_source_remove(std::exchange(soon, 0));
    if (still) g_source_remove(std::exchange(still, 0));
    if (popover) gtk_widget_unparent(std::exchange(popover, nullptr));
    text_view = nullptr;
}

Editor::Document* Editor::of(const std::string& key)
{
    const auto found = documents.find(key);
    return found == documents.end() ? nullptr : &found->second;
}

// The colours of a text, as the theme has them.
void Editor::dye(GtkTextBuffer* b)
{
    const Theme& now = theme();
    GtkTextTagTable* all = gtk_text_buffer_get_tag_table(b);
    const auto set = [&](const char* tag, const char* what, const char* color) { g_object_set(gtk_text_tag_table_lookup(all, tag), what, color, nullptr); };
    for (const auto& kind : KINDS) set(kind.name, "foreground", now.of(kind.color, kind.on_dark));
    set("part", "foreground", now.of("#3b4350", "#d5dae2")), set("part", "paragraph-background", now.of("#eceff3", "#30343b"));
    set("marked", "paragraph-background", now.of("#dfeafc", "#263a57"));
    set("found", "background", now.of("#ffe58a", "#6b5718")), set("pair", "background", now.of("#cfe3d4", "#3d5a45"));
}

void Editor::dye()
{
    for (auto& [key, one] : documents) dye(one.buffer);
    if (gutter) gtk_widget_queue_draw(gutter);
}

// ── the files ──

void Editor::open(const std::string& key, const std::string& title, const std::string& text)
{
    if (Document* one = of(key))
    {
        one->title = title;
        write(key, text);
        return draw_tabs();
    }
    Document made;
    made.title = title;
    made.buffer = gtk_text_buffer_new(nullptr);
    for (const auto& kind : KINDS) gtk_text_buffer_create_tag(made.buffer, kind.name, nullptr);
    gtk_text_buffer_create_tag(made.buffer, "part", "weight", PANGO_WEIGHT_BOLD, nullptr);
    gtk_text_buffer_create_tag(made.buffer, "marked", nullptr);
    gtk_text_buffer_create_tag(made.buffer, "wrong", "underline", PANGO_UNDERLINE_ERROR, nullptr);
    for (const char* one : {"found", "pair"}) gtk_text_buffer_create_tag(made.buffer, one, nullptr);
    dye(made.buffer);
    gtk_text_buffer_create_tag(made.buffer, "folded", "invisible", TRUE, nullptr);
    gtk_text_buffer_begin_irreversible_action(made.buffer);
    gtk_text_buffer_set_text(made.buffer, text.c_str(), -1);
    gtk_text_buffer_end_irreversible_action(made.buffer);
    g_object_set_data_full(G_OBJECT(made.buffer), "key", g_strdup(key.c_str()), g_free);
    g_signal_connect(made.buffer, "changed", G_CALLBACK(+[](GtkTextBuffer* b, Editor* self)
    {
        {
            const std::string text = all_of(b);
            std::lock_guard<std::mutex> lock(self->copies_mutex);
            self->copies[static_cast<const char*>(g_object_get_data(G_OBJECT(b), "key"))] = text;
        }
        paint(b, self);
        if (self->gutter) gtk_widget_queue_draw(self->gutter);
        if (!self->quiet && self->documents.count(self->shown_key) && b == self->buffer()) self->moved(true);
    }), this);
    g_signal_connect(made.buffer, "notify::cursor-position", G_CALLBACK(+[](GObject*, GParamSpec*, Editor* self) { if (!self->quiet) self->moved(false); }), this);
    documents[key] = made;
    {
        std::lock_guard<std::mutex> lock(copies_mutex);
        copies[key] = all_of(made.buffer);
    }
    order.push_back(key);
    paint(made.buffer, this);
    draw_tabs();
}

void Editor::close(const std::string& key)
{
    Document* one = of(key);
    if (!one || documents.size() < 2) return;
    const auto at = std::find(order.begin(), order.end(), key);
    const std::string next = at + 1 != order.end() ? *(at + 1) : *(at - 1);
    if (shown_key == key) show(next);
    order.erase(std::find(order.begin(), order.end(), key));
    if (main_key == key) main_key = next;
    g_signal_handlers_disconnect_by_data(one->buffer, this);
    g_object_unref(one->buffer);
    documents.erase(key);
    {
        std::lock_guard<std::mutex> lock(copies_mutex);
        copies.erase(key);
    }
    draw_tabs();
}

void Editor::show(const std::string& key)
{
    Document* one = of(key);
    if (!one || !text_view) return;
    close_offers();
    clear_fields();
    GtkAdjustment* place = gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(scroll));
    if (Document* before = of(shown_key)) before->scroll = gtk_adjustment_get_value(place);
    const bool other = shown_key != key;
    shown_key = key;
    gtk_text_view_set_buffer(GTK_TEXT_VIEW(text_view), one->buffer);
    if (other) vim.again(GTK_TEXT_VIEW(text_view));
    gtk_adjustment_set_value(place, one->scroll);
    gtk_widget_queue_draw(gutter);
    draw_tabs();
}

void Editor::title(const std::string& key, const std::string& title, bool changed, bool main)
{
    Document* one = of(key);
    if (!one) return;
    one->title = title, one->changed = changed;
    if (main) main_key = key;
    draw_tabs();
}

std::string Editor::read(const std::string& key) const
{
    std::lock_guard<std::mutex> lock(copies_mutex);
    const auto found = copies.find(key);
    return found == copies.end() ? std::string() : found->second;
}

void Editor::write(const std::string& key, const std::string& text)
{
    Document* one = of(key);
    if (!one) return;
    const std::string now = all_of(one->buffer);
    if (now == text) return;
    std::size_t head = 0, tail = 0;
    const std::size_t least = std::min(now.size(), text.size());
    while (head < least && now[head] == text[head]) head++;
    while (head && (static_cast<unsigned char>(now[head]) & 0xC0) == 0x80) head--;         // not within a letter
    while (head && head < text.size() && (static_cast<unsigned char>(text[head]) & 0xC0) == 0x80) head--;
    while (tail < least - head && now[now.size() - 1 - tail] == text[text.size() - 1 - tail]) tail++;
    while (tail && (static_cast<unsigned char>(now[now.size() - tail]) & 0xC0) == 0x80) tail--;
    const bool before = std::exchange(quiet, true);
    GtkTextIter a, b;
    gtk_text_buffer_get_iter_at_offset(one->buffer, &a, static_cast<int>(g_utf8_strlen(now.c_str(), static_cast<gssize>(head))));
    gtk_text_buffer_get_iter_at_offset(one->buffer, &b, static_cast<int>(g_utf8_strlen(now.c_str(), static_cast<gssize>(now.size() - tail))));
    gtk_text_buffer_begin_user_action(one->buffer);
    gtk_text_buffer_delete(one->buffer, &a, &b);
    gtk_text_buffer_insert(one->buffer, &a, text.data() + head, static_cast<int>(text.size() - tail - head));
    gtk_text_buffer_end_user_action(one->buffer);
    quiet = before;
}

void Editor::draw_tabs()
{
    if (!tabs) return;
    empty(tabs);
    const bool alone = order.size() == 1 && documents.at(order[0]).title.empty();
    gtk_widget_set_visible(tabs, !alone);
    for (const std::string& key : order)
    {
        const Document& one = documents.at(key);
        GtkWidget *tab = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0), *name = flat(((key == main_key && order.size() > 1 ? "\u25b6 " : "") + one.title + (one.changed ? " \u2022" : "")).c_str(), key.c_str());
        gtk_widget_add_css_class(tab, "m00nny-tab");
        if (key == shown_key) gtk_widget_add_css_class(tab, "m00nny-here");
        GtkWidget* away = flat("\u00d7");
        for (GtkWidget* button : {name, away})
        {
            g_object_set_data_full(G_OBJECT(button), "key", g_strdup(key.c_str()), g_free);
            g_object_set_data(G_OBJECT(button), "kind", const_cast<char*>(button == name ? "tab" : "close"));
            g_signal_connect(button, "clicked", G_CALLBACK(+[](GtkButton* b, Editor* self)
            {
                const std::string key = static_cast<const char*>(g_object_get_data(G_OBJECT(b), "key"));
                const std::string kind = static_cast<const char*>(g_object_get_data(G_OBJECT(b), "kind"));
                if (self->tell) self->tell(kind, key, 0);
            }), this);
            gtk_box_append(GTK_BOX(tab), button);
        }
        gtk_box_append(GTK_BOX(tabs), tab);
    }
}

// ── what the text looks like ──

// Comments, words in quotation marks, numbers, what is called and what the program knows: they read alike in a script and in the text of a scene.
void Editor::paint(GtkTextBuffer* b, Editor* self)
{
    static const std::vector<std::string> python = {"for", "in", "if", "elif", "else", "def", "return", "while", "import", "from", "as", "and", "or", "not", "lambda", "with", "True", "False", "None"};
    GtkTextIter first, last;
    gtk_text_buffer_get_bounds(b, &first, &last);
    for (const auto& kind : KINDS) gtk_text_buffer_remove_tag_by_name(b, kind.name, &first, &last);
    gtk_text_buffer_remove_tag_by_name(b, "part", &first, &last);
    const std::string text = all_of(b);
    const auto letter = [](char c) { return std::isalpha(static_cast<unsigned char>(c)) || c == '_' || (static_cast<unsigned char>(c) & 0x80); };
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    std::size_t bytes = 0;
    long letters = 0;                       // how many are before `bytes`: it only goes on
    const auto place = [&](std::size_t to)
    {
        for (; bytes < to; bytes++) letters += (static_cast<unsigned char>(text[bytes]) & 0xC0) != 0x80;
        return static_cast<int>(letters);
    };
    const auto tag = [&](std::size_t from, std::size_t to, const char* name)
    {
        GtkTextIter a, z;
        gtk_text_buffer_get_iter_at_offset(b, &a, place(from));
        gtk_text_buffer_get_iter_at_offset(b, &z, place(to));
        gtk_text_buffer_apply_tag_by_name(b, name, &a, &z);
    };
    for (std::size_t i = 0; i < text.size();)
    {
        std::size_t j = i + 1;
        if (text[i] == '#')
        {
            j = std::min(text.find('\n', i), text.size());
            const bool head = (!i || text[i - 1] == '\n') && heads(text.substr(i, 5));
            tag(i, j, head ? "part" : "comment");
            if (head && text.substr(i, j - i).find("[off]") != std::string::npos)       // what is left out reads as a comment
            {
                const std::size_t next = std::min({text.find("\n# %%", j), text.find("\n#%%", j), text.size()});
                tag(j, next, "comment");
                j = std::max(j, next);
            }
        }
        else if (text[i] == '"' || text[i] == '\'')
        {
            const std::string three(3, text[i]);
            if (text.compare(i, 3, three) == 0) j = std::min(text.find(three, i + 3), text.size() - std::min<std::size_t>(3, text.size())) + 3;
            else
            {
                while (j < text.size() && text[j] != text[i] && text[j] != '\n') j += text[j] == '\\' ? 2 : 1;
                j++;
            }
            j = std::min(std::max(j, i + 1), text.size());
            tag(i, j, "quoted");
        }
        else if (letter(text[i]))
        {
            while (j < text.size() && (letter(text[j]) || digit(text[j]))) j++;
            const std::string word = text.substr(i, j - i);
            if (std::find(python.begin(), python.end(), word) != python.end()) tag(i, j, "word");
            else if (std::find(self->known.begin(), self->known.end(), word) != self->known.end()) tag(i, j, "known");
        }
        else if (digit(text[i]))
        {
            while (j < text.size() && (digit(text[j]) || text[j] == '.' || text[j] == 'e')) j++;
            tag(i, j, "number");
        }
        i = j;
    }
}

void Editor::words(const std::vector<std::string>& all)
{
    known = all;
    for (auto& [key, one] : documents) paint(one.buffer, this);
}

void Editor::mark(const std::string& key, long first, long last)
{
    Document* one = of(key);
    if (!one) return;
    GtkTextIter a, b;
    gtk_text_buffer_get_bounds(one->buffer, &a, &b);
    gtk_text_buffer_remove_tag_by_name(one->buffer, "marked", &a, &b);
    if (first < 0) return;
    gtk_text_buffer_get_iter_at_line(one->buffer, &a, static_cast<int>(first));
    gtk_text_buffer_get_iter_at_line(one->buffer, &b, static_cast<int>(last));
    if (!gtk_text_iter_ends_line(&b)) gtk_text_iter_forward_to_line_end(&b);
    gtk_text_buffer_apply_tag_by_name(one->buffer, "marked", &a, &b);
    if (key == shown_key && text_view) gtk_text_view_scroll_to_iter(GTK_TEXT_VIEW(text_view), &a, 0.1, FALSE, 0, 0);
}

void Editor::problems(const std::string& key, std::vector<Problem> all)
{
    Document* one = of(key);
    if (!one) return;
    GtkTextIter a, b;
    gtk_text_buffer_get_bounds(one->buffer, &a, &b);
    gtk_text_buffer_remove_tag_by_name(one->buffer, "wrong", &a, &b);
    one->wrong = std::move(all);
    for (const Problem& p : one->wrong)
    {
        if (p.line >= gtk_text_buffer_get_line_count(one->buffer)) continue;
        gtk_text_buffer_get_iter_at_line(one->buffer, &a, static_cast<int>(p.line));
        while (g_unichar_isspace(gtk_text_iter_get_char(&a)) && !gtk_text_iter_ends_line(&a)) gtk_text_iter_forward_char(&a);
        b = a;
        if (!gtk_text_iter_ends_line(&b)) gtk_text_iter_forward_to_line_end(&b);
        gtk_text_buffer_apply_tag_by_name(one->buffer, "wrong", &a, &b);
    }
    gtk_widget_queue_draw(gutter);
}

void Editor::go(const std::string& key, long line, long column)
{
    if (!of(key)) return;
    if (key != shown_key) show(key);
    GtkTextIter at;
    gtk_text_buffer_get_iter_at_line(buffer(), &at, static_cast<int>(line));
    for (long i = 0; i < column && !gtk_text_iter_ends_line(&at); i++) gtk_text_iter_forward_char(&at);
    if (GtkTextTag* folded = gtk_text_tag_table_lookup(gtk_text_buffer_get_tag_table(buffer()), "folded"); gtk_text_iter_has_tag(&at, folded))
        for (int l = static_cast<int>(line); l >= 0; l--) if (heads(line_at(buffer(), l))) { fold(l, 0); break; }
    gtk_text_buffer_place_cursor(buffer(), &at);
    gtk_text_view_scroll_to_mark(GTK_TEXT_VIEW(text_view), gtk_text_buffer_get_insert(buffer()), 0.05, TRUE, 0, 0.25);
    gtk_widget_grab_focus(text_view);
}

void Editor::draw_gutter(cairo_t* cr, int width)
{
    GtkTextView* view = GTK_TEXT_VIEW(text_view);
    GdkRectangle seen;
    gtk_text_view_get_visible_rect(view, &seen);
    GtkTextIter at;
    gtk_text_view_get_line_at_y(view, &at, seen.y, nullptr);
    const int here = [&] { const GtkTextIter c = cursor(buffer()); return gtk_text_iter_get_line(&c); }();
    GtkTextTag* folded = gtk_text_tag_table_lookup(gtk_text_buffer_get_tag_table(buffer()), "folded");
    PangoLayout* layout = gtk_widget_create_pango_layout(text_view, "");
    PangoAttrList* small = pango_attr_list_new();
    pango_attr_list_insert(small, pango_attr_scale_new(0.85));
    pango_layout_set_attributes(layout, small);
    pango_attr_list_unref(small);
    const std::vector<Problem>& wrong = documents.at(shown_key).wrong;
    do
    {
        const int line = gtk_text_iter_get_line(&at);
        if (gtk_text_iter_has_tag(&at, folded)) continue;
        int y = 0, h = 0, wx = 0, wy = 0;
        gtk_text_view_get_line_yrange(view, &at, &y, &h);
        if (y > seen.y + seen.height) break;
        gtk_text_view_buffer_to_window_coords(view, GTK_TEXT_WINDOW_LEFT, 0, y, &wx, &wy);
        const bool bad = std::any_of(wrong.begin(), wrong.end(), [&](const Problem& p) { return p.line == line; });
        if (bad)
        {
            cairo_set_source_rgb(cr, 0.86, 0.26, 0.23);
            cairo_rectangle(cr, 0, wy, 4, h);
            cairo_fill(cr);
        }
        else
        {
            const std::array<double, 3> ink = line == here ? theme().of({0.16, 0.18, 0.22}, {0.90, 0.91, 0.93}) : theme().of({0.60, 0.63, 0.67}, {0.45, 0.47, 0.51});
            cairo_set_source_rgb(cr, ink[0], ink[1], ink[2]);
        }
        int w = 0, th = 0;
        pango_layout_set_text(layout, std::to_string(line + 1).c_str(), -1);
        pango_layout_get_pixel_size(layout, &w, &th);
        cairo_move_to(cr, width - 16 - w, wy + 2);
        pango_cairo_show_layout(cr, layout);
        if (heads(line_at(buffer(), line)))
        {
            GtkTextIter end = at;
            if (!gtk_text_iter_ends_line(&end)) gtk_text_iter_forward_to_line_end(&end);
            const bool shut = gtk_text_iter_has_tag(&end, folded);
            const std::array<double, 3> ink = theme().of({0.35, 0.39, 0.45}, {0.65, 0.68, 0.73});
            cairo_set_source_rgb(cr, ink[0], ink[1], ink[2]);
            const double x = width - 11, m = wy + th / 2.0 + 2;
            if (shut) cairo_move_to(cr, x, m - 4), cairo_line_to(cr, x + 5, m), cairo_line_to(cr, x, m + 4);
            else cairo_move_to(cr, x - 1, m - 2), cairo_line_to(cr, x + 7, m - 2), cairo_line_to(cr, x + 3, m + 3);
            cairo_fill(cr);
        }
    }
    while (gtk_text_iter_forward_line(&at));
    g_object_unref(layout);
}

void Editor::fold(int line, int to)
{
    GtkTextBuffer* b = buffer();
    if (line < 0 || line >= gtk_text_buffer_get_line_count(b) || !heads(line_at(b, line))) return;
    int last = line + 1;
    const int count = gtk_text_buffer_get_line_count(b);
    while (last < count && !heads(line_at(b, last))) last++;
    GtkTextIter from, until;
    gtk_text_buffer_get_iter_at_line(b, &from, line);
    if (!gtk_text_iter_ends_line(&from)) gtk_text_iter_forward_to_line_end(&from);
    gtk_text_buffer_get_iter_at_line(b, &until, last - 1);
    if (!gtk_text_iter_ends_line(&until)) gtk_text_iter_forward_to_line_end(&until);
    GtkTextTag* folded = gtk_text_tag_table_lookup(gtk_text_buffer_get_tag_table(b), "folded");
    const bool shut = gtk_text_iter_has_tag(&from, folded);
    if (shut) gtk_text_buffer_remove_tag(b, folded, &from, &until);
    if (to == 1 || (to < 0 && !shut))
    {
        const GtkTextIter c = cursor(b);
        if (gtk_text_iter_in_range(&c, &from, &until)) gtk_text_buffer_place_cursor(b, &from);
        gtk_text_buffer_apply_tag(b, folded, &from, &until);
    }
    gtk_widget_queue_draw(gutter);
}

// ── what is told of the cursor ──

void Editor::moved(bool wrote)
{
    if (!text_view) return;
    typed |= wrote;
    if (!wrote && popover && gtk_widget_get_visible(popover))
    {
        const GtkTextIter at = cursor(buffer());
        if (gtk_text_iter_get_offset(&at) < offered_from) close_offers();
    }
    if (!soon) soon = g_timeout_add(SOON, [](gpointer data) -> gboolean
    {
        Editor& self = *static_cast<Editor*>(data);
        self.soon = 0;
        const bool wrote = std::exchange(self.typed, false);
        GtkTextBuffer* b = self.buffer();
        const GtkTextIter at = cursor(b);
        gtk_widget_queue_draw(self.gutter);
        // the bracket that belongs to the one before the cursor
        GtkTextIter a, z;
        gtk_text_buffer_get_bounds(b, &a, &z);
        gtk_text_buffer_remove_tag_by_name(b, "pair", &a, &z);
        GtkTextIter one = at;
        static const std::string in = "([{", out = ")]}";
        const auto kind = [](const std::string& of, gunichar c) { return c < 128 ? of.find(static_cast<char>(c)) : std::string::npos; };
        if (gtk_text_iter_backward_char(&one))
        {
            const gunichar c = gtk_text_iter_get_char(&one);
            const std::size_t opens = kind(in, c), shuts = kind(out, c);
            if (opens != std::string::npos || shuts != std::string::npos)
            {
                const std::size_t which = opens != std::string::npos ? opens : shuts;
                GtkTextIter other = one;
                int deep = 1;
                while (deep && (opens != std::string::npos ? gtk_text_iter_forward_char(&other) : gtk_text_iter_backward_char(&other)))
                {
                    const gunichar d = gtk_text_iter_get_char(&other);
                    if (kind(in, d) == which) deep += opens != std::string::npos ? 1 : -1;
                    if (kind(out, d) == which) deep += opens != std::string::npos ? -1 : 1;
                }
                if (!deep) for (GtkTextIter p : {one, other})
                {
                    GtkTextIter q = p;
                    gtk_text_iter_forward_char(&q);
                    gtk_text_buffer_apply_tag_by_name(b, "pair", &p, &q);
                }
            }
        }
        if (!self.tell) return G_SOURCE_REMOVE;
        self.tell(wrote ? "typed" : "caret", self.shown_key, gtk_text_iter_get_offset(&at));
        Document* d = self.of(self.shown_key);
        const long line = gtk_text_iter_get_line(&at);
        if (d && std::exchange(d->line, line) != line && gtk_widget_has_focus(self.text_view)) self.tell("cursor", self.shown_key, line);
        return G_SOURCE_REMOVE;
    }, this);
    if (!wrote) return;
    if (still) g_source_remove(still);
    still = g_timeout_add(STILL, [](gpointer data) -> gboolean
    {
        Editor& self = *static_cast<Editor*>(data);
        self.still = 0;
        if (self.tell) self.tell("edited", self.shown_key, 0);
        return G_SOURCE_REMOVE;
    }, this);
}

void Editor::hint(const std::string& markup, const std::string& wrong)
{
    gtk_label_set_markup(GTK_LABEL(hint_label), markup.c_str());
    gtk_label_set_text(GTK_LABEL(wrong_label), wrong.c_str());
    gtk_widget_set_visible(wrong_label, !wrong.empty());
}

// ── what may stand here ──

void Editor::build_offers()
{
    popover = gtk_popover_new();
    gtk_popover_set_autohide(GTK_POPOVER(popover), FALSE);
    gtk_popover_set_has_arrow(GTK_POPOVER(popover), FALSE);
    gtk_popover_set_position(GTK_POPOVER(popover), GTK_POS_BOTTOM);
    gtk_widget_set_halign(popover, GTK_ALIGN_START);
    gtk_widget_set_can_focus(popover, FALSE);
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4), *in = gtk_scrolled_window_new();
    offers = gtk_list_box_new();
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(in), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_scrolled_window_set_max_content_height(GTK_SCROLLED_WINDOW(in), 230);
    gtk_scrolled_window_set_propagate_natural_height(GTK_SCROLLED_WINDOW(in), TRUE);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(in), offers);
    gtk_widget_set_size_request(in, 380, -1);
    detail = gtk_label_new("");
    gtk_label_set_xalign(GTK_LABEL(detail), 0);
    gtk_label_set_wrap(GTK_LABEL(detail), TRUE);
    gtk_label_set_max_width_chars(GTK_LABEL(detail), 48);
    gtk_widget_add_css_class(detail, "dim-label");
    gtk_box_append(GTK_BOX(box), in);
    gtk_box_append(GTK_BOX(box), detail);
    gtk_popover_set_child(GTK_POPOVER(popover), box);
    g_signal_connect(offers, "row-activated", G_CALLBACK(+[](GtkListBox*, GtkListBoxRow* row, Editor* self) { self->choose(gtk_list_box_row_get_index(row)); self->accept(); }), this);
    gtk_widget_set_parent(popover, text_view);
}

void Editor::offer(long from, std::vector<Offer> all)
{
    if (!text_view) return;
    if (all.empty()) return close_offers();
    offered = std::move(all), offered_from = from;
    bare(offers);
    for (const Offer& one : offered)
    {
        GtkWidget *row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 12), *name = gtk_label_new(one.label.c_str()), *what = gtk_label_new(one.what.c_str());
        gtk_widget_add_css_class(name, "monospace");
        gtk_widget_add_css_class(what, "dim-label");
        gtk_widget_set_hexpand(name, TRUE);
        gtk_label_set_xalign(GTK_LABEL(name), 0);
        gtk_label_set_ellipsize(GTK_LABEL(what), PANGO_ELLIPSIZE_END);
        gtk_label_set_max_width_chars(GTK_LABEL(what), 30);
        gtk_box_append(GTK_BOX(row), name);
        gtk_box_append(GTK_BOX(row), what);
        gtk_list_box_append(GTK_LIST_BOX(offers), row);
    }
    GtkTextIter at;
    gtk_text_buffer_get_iter_at_offset(buffer(), &at, static_cast<int>(from));
    GdkRectangle place, there;
    gtk_text_view_get_iter_location(GTK_TEXT_VIEW(text_view), &at, &place);
    there = place;
    gtk_text_view_buffer_to_window_coords(GTK_TEXT_VIEW(text_view), GTK_TEXT_WINDOW_WIDGET, place.x, place.y, &there.x, &there.y);
    there.width = 1;
    gtk_popover_set_pointing_to(GTK_POPOVER(popover), &there);
    gtk_popover_popup(GTK_POPOVER(popover));
    choose(0);
}

void Editor::choose(int which)
{
    const int count = static_cast<int>(offered.size());
    if (!count) return;
    GtkListBoxRow* row = gtk_list_box_get_row_at_index(GTK_LIST_BOX(offers), std::clamp(which, 0, count - 1));
    gtk_list_box_select_row(GTK_LIST_BOX(offers), row);
    gtk_label_set_text(GTK_LABEL(detail), offered[static_cast<std::size_t>(std::clamp(which, 0, count - 1))].detail.c_str());
    graphene_rect_t box;
    if (gtk_widget_compute_bounds(GTK_WIDGET(row), offers, &box))
        gtk_adjustment_clamp_page(gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(gtk_widget_get_ancestor(offers, GTK_TYPE_SCROLLED_WINDOW))), box.origin.y, box.origin.y + box.size.height);
}

void Editor::close_offers()
{
    offered.clear();
    if (popover) gtk_popover_popdown(GTK_POPOVER(popover));
}

void Editor::accept()
{
    GtkListBoxRow* row = gtk_list_box_get_selected_row(GTK_LIST_BOX(offers));
    const int which = row ? gtk_list_box_row_get_index(row) : -1;
    if (which < 0 || which >= static_cast<int>(offered.size())) return close_offers();
    const std::string text = offered[static_cast<std::size_t>(which)].insert;
    const long from = offered_from;
    close_offers();
    put_in(from, text);
    gtk_widget_grab_focus(text_view);
}

// In place of what is from there to the cursor. What stands in ‹ › is to be filled in: Tab goes from one to the next.
void Editor::put_in(long from, const std::string& text)
{
    GtkTextBuffer* b = buffer();
    clear_fields();
    GtkTextIter a, z = cursor(b);
    gtk_text_buffer_get_iter_at_offset(b, &a, static_cast<int>(from));
    gtk_text_buffer_begin_user_action(b);
    gtk_text_buffer_delete(b, &a, &z);
    GtkTextMark* open = nullptr;
    std::size_t i = 0;
    while (i <= text.size())
    {
        const std::size_t in = text.find(FIELD_IN, i), out = text.find(FIELD_OUT, i), next = std::min({in, out, text.size()});
        gtk_text_buffer_insert(b, &a, text.data() + i, static_cast<int>(next - i));
        if (next == text.size()) break;
        if (next == in) open = gtk_text_buffer_create_mark(b, nullptr, &a, TRUE);
        else if (open) fields.emplace_back(std::exchange(open, nullptr), gtk_text_buffer_create_mark(b, nullptr, &a, TRUE));
        i = next + std::strlen(FIELD_IN);
    }
    gtk_text_buffer_end_user_action(b);
    for (auto& [first, last] : fields)          // what is typed at the end of a field belongs to it
    {
        GtkTextIter at;
        gtk_text_buffer_get_iter_at_mark(b, &at, last);
        gtk_text_buffer_delete_mark(b, last);
        last = gtk_text_buffer_create_mark(b, nullptr, &at, FALSE);
    }
    gtk_text_buffer_place_cursor(b, &a);
    fields.emplace_back(gtk_text_buffer_create_mark(b, nullptr, &a, FALSE), gtk_text_buffer_create_mark(b, nullptr, &a, FALSE));
    next_field();
}

bool Editor::next_field()
{
    if (fields.empty()) return false;
    GtkTextIter a, z;
    gtk_text_buffer_get_iter_at_mark(buffer(), &a, fields.front().first);
    gtk_text_buffer_get_iter_at_mark(buffer(), &z, fields.front().second);
    gtk_text_buffer_delete_mark(buffer(), fields.front().first);
    gtk_text_buffer_delete_mark(buffer(), fields.front().second);
    fields.erase(fields.begin());
    gtk_text_buffer_select_range(buffer(), &z, &a);
    gtk_text_view_scroll_mark_onscreen(GTK_TEXT_VIEW(text_view), gtk_text_buffer_get_insert(buffer()));
    return true;
}

void Editor::clear_fields()
{
    if (!documents.count(shown_key)) return;
    for (auto& [first, last] : fields) gtk_text_buffer_delete_mark(buffer(), first), gtk_text_buffer_delete_mark(buffer(), last);
    fields.clear();
}

// ── keys ──

gboolean Editor::key(guint key, GdkModifierType held)
{
    GtkTextBuffer* b = buffer();
    const bool enter = key == GDK_KEY_Return || key == GDK_KEY_KP_Enter, with = commands(held), alt = held & GDK_ALT_MASK;
    if (enter && with) { close_offers(); if (take) take(); return TRUE; }
    if (vim.on() && (offered.empty() || key == GDK_KEY_Escape) && vim.key(GTK_TEXT_VIEW(text_view), key, held)) return close_offers(), TRUE;
    if (!offered.empty())
    {
        GtkListBoxRow* row = gtk_list_box_get_selected_row(GTK_LIST_BOX(offers));
        const int at = row ? gtk_list_box_row_get_index(row) : 0;
        if (key == GDK_KEY_Down || key == GDK_KEY_Up) return choose(at + (key == GDK_KEY_Down ? 1 : -1)), TRUE;
        if (enter || key == GDK_KEY_Tab) return accept(), TRUE;
        if (key == GDK_KEY_Escape) return close_offers(), TRUE;
    }
    if ((with && key == GDK_KEY_space) || (alt && key == GDK_KEY_Escape))           // the second one on a Mac, where the first is the system's
        return tell && tell("ask", shown_key, [&] { const GtkTextIter c = cursor(b); return gtk_text_iter_get_offset(&c); }());
    if (key == GDK_KEY_Escape)
    {
        if (gtk_widget_get_visible(find_bar)) return act("find"), TRUE;
        return clear_fields(), FALSE;
    }
    if (with && (key == GDK_KEY_slash)) return act("comment");
    if (with && gdk_keyval_to_lower(key) == GDK_KEY_f) return act("find");
    if (with && gdk_keyval_to_lower(key) == GDK_KEY_d) return act("copy_line");
    if (with && gdk_keyval_to_lower(key) == GDK_KEY_z) return act(held & GDK_SHIFT_MASK ? "redo" : "undo");
    if (with && gdk_keyval_to_lower(key) == GDK_KEY_y) return act("redo");
    if (alt && (key == GDK_KEY_Up || key == GDK_KEY_Down)) return act(key == GDK_KEY_Up ? "line_up" : "line_down");
    if (with || alt) return FALSE;
    if (enter) return indent(true), TRUE;
    if (key == GDK_KEY_ISO_Left_Tab || (key == GDK_KEY_Tab && (held & GDK_SHIFT_MASK))) return shift(false), TRUE;
    if (key == GDK_KEY_Tab)
    {
        if (next_field()) return TRUE;
        GtkTextIter a, z;
        if (gtk_text_buffer_get_selection_bounds(b, &a, &z) && gtk_text_iter_get_line(&a) != gtk_text_iter_get_line(&z)) return shift(true), TRUE;
        return indent(false), TRUE;
    }
    // brackets and quotation marks come in pairs
    static const std::string in = "([{\"'", out = ")]}\"'";
    const gunichar c = gdk_keyval_to_unicode(key);
    GtkTextIter at = cursor(b), before = at;
    const gunichar next = gtk_text_iter_get_char(&at), last = gtk_text_iter_backward_char(&before) ? gtk_text_iter_get_char(&before) : 0;
    if (c && c < 128 && out.find(static_cast<char>(c)) != std::string::npos && next == c && !gtk_text_buffer_get_has_selection(b))
    {
        gtk_text_iter_forward_char(&at);
        gtk_text_buffer_place_cursor(b, &at);
        return TRUE;
    }
    if (const std::size_t kind = c && c < 128 ? in.find(static_cast<char>(c)) : std::string::npos; kind != std::string::npos)
    {
        GtkTextIter a, z;
        if (gtk_text_buffer_get_selection_bounds(b, &a, &z) && fields.empty() && kind < 5)
        {
            const std::string round = std::string(1, in[kind]) + between(b, &a, &z) + out[kind];
            gtk_text_buffer_begin_user_action(b);
            gtk_text_buffer_delete(b, &a, &z);
            gtk_text_buffer_insert(b, &a, round.c_str(), -1);
            gtk_text_buffer_end_user_action(b);
            return TRUE;
        }
        const bool room = !next || g_unichar_isspace(next) || (next < 128 && std::strchr(")]},:", static_cast<int>(next)));
        const bool word = kind >= 3 && (g_unichar_isalnum(last) || last == c) && last != 'f' && last != 'r';
        if (!room || word) return FALSE;
        gtk_text_buffer_begin_user_action(b);
        gtk_text_buffer_delete_selection(b, TRUE, TRUE);
        gtk_text_buffer_insert_at_cursor(b, (std::string(1, in[kind]) + out[kind]).c_str(), 2);
        at = cursor(b);
        gtk_text_iter_backward_char(&at);
        gtk_text_buffer_place_cursor(b, &at);
        gtk_text_buffer_end_user_action(b);
        return TRUE;
    }
    if (key == GDK_KEY_BackSpace && last && last < 128 && next < 128 && !gtk_text_buffer_get_has_selection(b))
        if (const std::size_t kind = in.find(static_cast<char>(last)); kind != std::string::npos && static_cast<gunichar>(out[kind]) == next)
        {
            gtk_text_iter_forward_char(&at);
            gtk_text_buffer_begin_user_action(b);
            gtk_text_buffer_delete(b, &before, &at);
            gtk_text_buffer_end_user_action(b);
            return TRUE;
        }
    return FALSE;
}

// A new line begins under the one before, four places farther in after a colon or an open bracket; a tab is four places.
void Editor::indent(bool line)
{
    GtkTextBuffer* b = buffer();
    std::string put = "    ";
    gtk_text_buffer_begin_user_action(b);
    gtk_text_buffer_delete_selection(b, TRUE, TRUE);
    if (line)
    {
        GtkTextIter to = cursor(b), from = to;
        gtk_text_iter_set_line_offset(&from, 0);
        const std::string before = between(b, &from, &to);
        const std::size_t in = std::min(before.find_first_not_of(' '), before.size()), last = before.find_last_not_of(' ');
        put = "\n" + std::string(in, ' ') + (last != std::string::npos && std::strchr(":([{", before[last]) ? "    " : "");
    }
    gtk_text_buffer_insert_at_cursor(b, put.c_str(), -1);
    gtk_text_buffer_end_user_action(b);
    gtk_text_view_scroll_mark_onscreen(GTK_TEXT_VIEW(text_view), gtk_text_buffer_get_insert(b));
}

void Editor::each_line(const std::function<void(GtkTextIter*)>& act)
{
    GtkTextBuffer* b = buffer();
    GtkTextIter a, z;
    if (!gtk_text_buffer_get_selection_bounds(b, &a, &z)) a = z = cursor(b);
    int first = gtk_text_iter_get_line(&a), last = gtk_text_iter_get_line(&z);
    if (last > first && gtk_text_iter_starts_line(&z)) last--;
    gtk_text_buffer_begin_user_action(b);
    for (int line = first; line <= last; line++)
    {
        GtkTextIter at;
        gtk_text_buffer_get_iter_at_line(b, &at, line);
        act(&at);
    }
    gtk_text_buffer_end_user_action(b);
}

void Editor::comment()
{
    GtkTextBuffer* b = buffer();
    bool all = true;
    std::size_t least = 1000;
    each_line([&](GtkTextIter* at)
    {
        const std::string line = line_at(b, gtk_text_iter_get_line(at));
        const std::size_t in = line.find_first_not_of(' ');
        if (in == std::string::npos) return;
        all = all && line[in] == '#';
        least = std::min(least, in);
    });
    each_line([&](GtkTextIter* at)
    {
        const std::string line = line_at(b, gtk_text_iter_get_line(at));
        const std::size_t in = line.find_first_not_of(' ');
        if (in == std::string::npos) return;
        gtk_text_iter_forward_chars(at, static_cast<int>(all ? in : least));
        if (!all) return gtk_text_buffer_insert(b, at, "# ", 2);
        GtkTextIter to = *at;
        gtk_text_iter_forward_chars(&to, line.compare(in, 2, "# ") == 0 ? 2 : 1);
        gtk_text_buffer_delete(b, at, &to);
    });
}

void Editor::shift(bool in)
{
    GtkTextBuffer* b = buffer();
    each_line([&](GtkTextIter* at)
    {
        if (in) return gtk_text_buffer_insert(b, at, "    ", 4);
        const std::string line = line_at(b, gtk_text_iter_get_line(at));
        GtkTextIter to = *at;
        gtk_text_iter_forward_chars(&to, static_cast<int>(std::min<std::size_t>({4, line.find_first_not_of(' '), line.size()})));
        gtk_text_buffer_delete(b, at, &to);
    });
}

bool Editor::act(const std::string& what)
{
    if (!text_view) return false;
    GtkTextBuffer* b = buffer();
    if (what == "vim on" || what == "vim off") { vim.turn(GTK_TEXT_VIEW(text_view), what == "vim on"); return true; }
    if (what == "undo" || what == "redo")
    {
        close_offers();
        const bool can = what == "undo" ? gtk_text_buffer_get_can_undo(b) : gtk_text_buffer_get_can_redo(b);
        if (can) what == "undo" ? gtk_text_buffer_undo(b) : gtk_text_buffer_redo(b);
        if (can && tell) tell("back", shown_key, 0);
        return true;
    }
    GdkClipboard* board = gtk_widget_get_clipboard(text_view);
    if (what == "cut") gtk_text_buffer_cut_clipboard(b, board, TRUE);
    else if (what == "copy") gtk_text_buffer_copy_clipboard(b, board);
    else if (what == "paste") gtk_text_buffer_paste_clipboard(b, board, nullptr, TRUE);
    else if (what == "all")
    {
        GtkTextIter first, last;
        gtk_text_buffer_get_bounds(b, &first, &last);
        gtk_text_buffer_select_range(b, &first, &last);
    }
    else if (what.rfind("put:", 0) == 0 || what.rfind("name:", 0) == 0)       // a line of its own, or a word where the cursor is
    {
        const bool line = what[0] == 'p';
        GtkTextIter at = cursor(b);
        std::string text = what.substr(line ? 4 : 5);
        if (line && line_at(b, gtk_text_iter_get_line(&at)).find_first_not_of(' ') != std::string::npos)
        {
            if (!gtk_text_iter_ends_line(&at)) gtk_text_iter_forward_to_line_end(&at);
            text = "\n" + text;
        }
        gtk_text_buffer_place_cursor(b, &at);
        put_in(gtk_text_iter_get_offset(&at), text);
        gtk_widget_grab_focus(text_view);
    }
    else if (what == "comment") comment();
    else if (what == "copy_line")
    {
        GtkTextIter at = cursor(b);
        const std::string line = line_at(b, gtk_text_iter_get_line(&at));
        if (!gtk_text_iter_ends_line(&at)) gtk_text_iter_forward_to_line_end(&at);
        gtk_text_buffer_begin_user_action(b);
        gtk_text_buffer_insert(b, &at, ("\n" + line).c_str(), -1);
        gtk_text_buffer_end_user_action(b);
        gtk_text_buffer_place_cursor(b, &at);
    }
    else if (what == "line_up" || what == "line_down")
    {
        GtkTextIter at = cursor(b);
        const int line = gtk_text_iter_get_line(&at), column = gtk_text_iter_get_line_offset(&at), upper = what == "line_up" ? line - 1 : line;
        if (upper < 0 || upper + 1 >= gtk_text_buffer_get_line_count(b)) return true;
        const std::string one = line_at(b, upper), two = line_at(b, upper + 1);
        GtkTextIter from, to;
        gtk_text_buffer_get_iter_at_line(b, &from, upper);
        gtk_text_buffer_get_iter_at_line(b, &to, upper + 1);
        if (!gtk_text_iter_ends_line(&to)) gtk_text_iter_forward_to_line_end(&to);
        gtk_text_buffer_begin_user_action(b);
        gtk_text_buffer_delete(b, &from, &to);
        gtk_text_buffer_insert(b, &from, (two + "\n" + one).c_str(), -1);
        gtk_text_buffer_end_user_action(b);
        gtk_text_buffer_get_iter_at_line_offset(b, &at, what == "line_up" ? line - 1 : line + 1, column);
        gtk_text_buffer_place_cursor(b, &at);
    }
    else if (what == "find")
    {
        const bool on = !gtk_widget_get_visible(find_bar);
        gtk_widget_set_visible(find_bar, on);
        GtkTextIter a, z;
        if (on)
        {
            if (gtk_text_buffer_get_selection_bounds(b, &a, &z) && gtk_text_iter_get_line(&a) == gtk_text_iter_get_line(&z)) gtk_editable_set_text(GTK_EDITABLE(find_entry), between(b, &a, &z).c_str());
            gtk_widget_grab_focus(find_entry);
        }
        else
        {
            gtk_text_buffer_get_bounds(b, &a, &z);
            gtk_text_buffer_remove_tag_by_name(b, "found", &a, &z);
            gtk_widget_grab_focus(text_view);
        }
    }
    else if (what == "fold" || what == "unfold")
        for (int line = 0; line < gtk_text_buffer_get_line_count(b); line++) fold(line, what == "fold" ? 1 : 0);
    else return false;
    return true;
}

// ── to find ──

void Editor::find(bool back, bool again)
{
    GtkTextBuffer* b = buffer();
    GtkTextIter first, last, a, z;
    gtk_text_buffer_get_bounds(b, &first, &last);
    gtk_text_buffer_remove_tag_by_name(b, "found", &first, &last);
    const char* what = gtk_editable_get_text(GTK_EDITABLE(find_entry));
    if (!*what) return gtk_label_set_text(GTK_LABEL(find_count), "");
    int count = 0, here = 0;
    GtkTextIter from, to;
    if (!gtk_text_buffer_get_selection_bounds(b, &from, &to)) from = to = cursor(b);
    const int start = gtk_text_iter_get_offset(back || !again ? &from : &to);
    std::vector<std::pair<int, int>> all;
    for (GtkTextIter at = first; gtk_text_iter_forward_search(&at, what, GTK_TEXT_SEARCH_CASE_INSENSITIVE, &a, &z, nullptr); at = z)
    {
        gtk_text_buffer_apply_tag_by_name(b, "found", &a, &z);
        all.emplace_back(gtk_text_iter_get_offset(&a), gtk_text_iter_get_offset(&z));
    }
    count = static_cast<int>(all.size());
    if (count)
    {
        here = back ? count - 1 : 0;
        if (back) { for (int i = 0; i < count; i++) if (all[static_cast<std::size_t>(i)].first < start) here = i; }
        else for (int i = count - 1; i >= 0; i--) if (all[static_cast<std::size_t>(i)].first >= start) here = i;
        gtk_text_buffer_get_iter_at_offset(b, &a, all[static_cast<std::size_t>(here)].first);
        gtk_text_buffer_get_iter_at_offset(b, &z, all[static_cast<std::size_t>(here)].second);
        gtk_text_buffer_select_range(b, &z, &a);
        gtk_text_view_scroll_to_iter(GTK_TEXT_VIEW(text_view), &a, 0.1, FALSE, 0, 0);
    }
    gtk_label_set_text(GTK_LABEL(find_count), (std::to_string(count ? here + 1 : 0) + " / " + std::to_string(count)).c_str());
}

void Editor::replace(bool all)
{
    GtkTextBuffer* b = buffer();
    const std::string what = gtk_editable_get_text(GTK_EDITABLE(find_entry)), put = gtk_editable_get_text(GTK_EDITABLE(put_entry));
    if (what.empty()) return;
    GtkTextIter a, z, at;
    gtk_text_buffer_begin_user_action(b);
    if (all)
    {
        gtk_text_buffer_get_start_iter(b, &at);
        while (gtk_text_iter_forward_search(&at, what.c_str(), GTK_TEXT_SEARCH_CASE_INSENSITIVE, &a, &z, nullptr))
        {
            gtk_text_buffer_delete(b, &a, &z);
            gtk_text_buffer_insert(b, &a, put.c_str(), -1);
            at = a;
        }
    }
    else if (gtk_text_buffer_get_selection_bounds(b, &a, &z) && Held(g_utf8_casefold(between(b, &a, &z).c_str(), -1)) && std::string(Held(g_utf8_casefold(between(b, &a, &z).c_str(), -1)).get()) == Held(g_utf8_casefold(what.c_str(), -1)).get())
    {
        gtk_text_buffer_delete(b, &a, &z);
        gtk_text_buffer_insert(b, &a, put.c_str(), -1);
    }
    gtk_text_buffer_end_user_action(b);
    find(false, true);
}

GtkWidget* Editor::build_find()
{
    find_bar = gtk_box_new(GTK_ORIENTATION_VERTICAL, 3);
    gtk_widget_add_css_class(find_bar, "m00nny-find");
    GtkWidget *above = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4), *below = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    find_entry = gtk_entry_new(), put_entry = gtk_entry_new(), find_count = gtk_label_new("");
    for (GtkWidget* one : {find_entry, put_entry}) gtk_widget_set_hexpand(one, TRUE);
    g_signal_connect(find_entry, "changed", G_CALLBACK(+[](GtkEditable*, Editor* self) { self->find(false, false); }), this);
    g_signal_connect(find_entry, "activate", G_CALLBACK(+[](GtkEntry*, Editor* self) { self->find(false, true); }), this);
    g_signal_connect(put_entry, "activate", G_CALLBACK(+[](GtkEntry*, Editor* self) { self->replace(false); }), this);
    GtkWidget *up = flat("\u2191"), *down = flat("\u2193"), *shut = flat("\u00d7"), *one = flat("Replace"), *all = flat("All");
    g_signal_connect(up, "clicked", G_CALLBACK(+[](GtkButton*, Editor* self) { self->find(true, true); }), this);
    g_signal_connect(down, "clicked", G_CALLBACK(+[](GtkButton*, Editor* self) { self->find(false, true); }), this);
    g_signal_connect(shut, "clicked", G_CALLBACK(+[](GtkButton*, Editor* self) { self->act("find"); }), this);
    g_signal_connect(one, "clicked", G_CALLBACK(+[](GtkButton*, Editor* self) { self->replace(false); }), this);
    g_signal_connect(all, "clicked", G_CALLBACK(+[](GtkButton*, Editor* self) { self->replace(true); }), this);
    named["replace"] = one, named["replace_all"] = all, named["find"] = find_entry, named["put"] = put_entry;
    for (GtkWidget* w : {find_entry, find_count, up, down, shut}) gtk_box_append(GTK_BOX(above), w);
    for (GtkWidget* w : {put_entry, one, all}) gtk_box_append(GTK_BOX(below), w);
    gtk_box_append(GTK_BOX(find_bar), above);
    gtk_box_append(GTK_BOX(find_bar), below);
    GtkEventController* keys = gtk_event_controller_key_new();
    g_signal_connect(keys, "key-pressed", G_CALLBACK(+[](GtkEventControllerKey*, guint key, guint, GdkModifierType, Editor* self) -> gboolean
        { return key == GDK_KEY_Escape && self->act("find"); }), this);
    gtk_widget_add_controller(find_bar, keys);
    gtk_widget_set_visible(find_bar, FALSE);
    return find_bar;
}

// ── beside it: the files and the parts ──

void Editor::fill(GtkWidget* list, const std::vector<Part>& all, bool switches)
{
    bare(list);
    int which = 0;
    for (const Part& one : all)
    {
        GtkWidget *row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4), *name = gtk_label_new(one.title.c_str());
        g_object_set_data_full(G_OBJECT(row), "path", g_strdup(one.path.c_str()), g_free);
        gtk_label_set_xalign(GTK_LABEL(name), 0);
        gtk_label_set_ellipsize(GTK_LABEL(name), PANGO_ELLIPSIZE_END);
        gtk_widget_set_hexpand(name, TRUE);
        gtk_widget_set_tooltip_text(row, one.note.c_str());
        if (switches)
        {
            GtkWidget* on = gtk_check_button_new();
            gtk_check_button_set_active(GTK_CHECK_BUTTON(on), one.on);
            gtk_widget_set_focus_on_click(on, FALSE);
            g_object_set_data(G_OBJECT(on), "which", GINT_TO_POINTER(which));
            g_signal_connect(on, "toggled", G_CALLBACK(+[](GtkCheckButton* c, Editor* self)
                { if (self->tell) self->tell("part", gtk_check_button_get_active(c) ? "on" : "off", GPOINTER_TO_INT(g_object_get_data(G_OBJECT(c), "which"))); }), this);
            gtk_box_append(GTK_BOX(row), on);
        }
        if (!one.on) gtk_widget_add_css_class(name, "dim-label");
        if (one.here) gtk_widget_add_css_class(name, "heading");
        gtk_box_append(GTK_BOX(row), name);
        gtk_list_box_append(GTK_LIST_BOX(list), row);
        which++;
    }
}

void Editor::parts(const std::vector<Part>& all) { fill(part_list, all, true); }
void Editor::files(const std::vector<Part>& all) { fill(file_list, all, false); }

GtkWidget* Editor::build_side()
{
    side_box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 2);
    gtk_widget_add_css_class(side_box, "m00nny-side");
    const auto section = [&](const char* name, GtkWidget*& list, const char* add)
    {
        GtkWidget *head = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 2), *title = gtk_label_new(name), *more = flat("+"), *in = gtk_scrolled_window_new();
        gtk_widget_add_css_class(title, "heading");
        gtk_label_set_xalign(GTK_LABEL(title), 0);
        gtk_widget_set_hexpand(title, TRUE);
        named[name] = title, named[std::string(add) + "_tip"] = more;
        g_object_set_data(G_OBJECT(more), "add", const_cast<char*>(add));
        g_signal_connect(more, "clicked", G_CALLBACK(+[](GtkButton* b, Editor* self) { if (self->tell) self->tell("part", static_cast<const char*>(g_object_get_data(G_OBJECT(b), "add")), -1); }), this);
        list = gtk_list_box_new();
        gtk_list_box_set_selection_mode(GTK_LIST_BOX(list), GTK_SELECTION_NONE);
        gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(in), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
        gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(in), list);
        gtk_widget_set_vexpand(in, TRUE);
        gtk_box_append(GTK_BOX(head), title);
        gtk_box_append(GTK_BOX(head), more);
        gtk_box_append(GTK_BOX(side_box), head);
        gtk_box_append(GTK_BOX(side_box), in);
    };
    section("files", file_list, "new_file");
    section("parts", part_list, "new_part");
    g_signal_connect(file_list, "row-activated", G_CALLBACK(+[](GtkListBox*, GtkListBoxRow* row, Editor* self)
        { if (self->tell) self->tell("path", static_cast<const char*>(g_object_get_data(G_OBJECT(gtk_list_box_row_get_child(row)), "path")), 0); }), this);
    g_signal_connect(part_list, "row-activated", G_CALLBACK(+[](GtkListBox*, GtkListBoxRow* row, Editor* self)
        { if (self->tell) self->tell("part", "go", gtk_list_box_row_get_index(row)); }), this);
    gtk_widget_set_size_request(side_box, 130, -1);
    gtk_widget_set_visible(side_box, FALSE);
    return side_box;
}

void Editor::side(bool on) { gtk_widget_set_visible(side_box, on); }

void Editor::say(const std::map<std::string, std::string>& all)
{
    for (const auto& [name, text] : all)
    {
        const auto found = named.find(name);
        if (found == named.end()) continue;
        GtkWidget* one = found->second;
        if (name.size() > 4 && name.compare(name.size() - 4, 4, "_tip") == 0) gtk_widget_set_tooltip_text(one, text.c_str());
        else if (GTK_IS_ENTRY(one)) gtk_entry_set_placeholder_text(GTK_ENTRY(one), text.c_str());
        else if (GTK_IS_LABEL(one)) gtk_label_set_text(GTK_LABEL(one), text.c_str());
        else gtk_button_set_label(GTK_BUTTON(one), text.c_str());
    }
}

void Editor::build()
{
    text_view = gtk_text_view_new();
    GtkTextView* view = GTK_TEXT_VIEW(text_view);
    gtk_widget_add_css_class(text_view, "m00nny-script");
    gtk_text_view_set_monospace(view, TRUE);
    gtk_text_view_set_wrap_mode(view, GTK_WRAP_WORD_CHAR);
    for (const auto margin : {gtk_text_view_set_left_margin, gtk_text_view_set_right_margin, gtk_text_view_set_top_margin, gtk_text_view_set_bottom_margin}) margin(view, 6);
    GtkEventController* keys = gtk_event_controller_key_new();
    gtk_event_controller_set_propagation_phase(keys, GTK_PHASE_CAPTURE);
    g_signal_connect(keys, "key-pressed", G_CALLBACK(+[](GtkEventControllerKey*, guint k, guint code, GdkModifierType held, Editor* self) -> gboolean { return self->key(commands(held) || self->vim.latin() ? latin(k, code) : k, held); }), this);
    gtk_widget_add_controller(text_view, keys);
    GtkEventController* focus = gtk_event_controller_focus_new();
    g_signal_connect(focus, "leave", G_CALLBACK(+[](GtkEventControllerFocus*, Editor* self) { self->close_offers(); }), this);
    gtk_widget_add_controller(text_view, focus);

    gutter = gtk_drawing_area_new();
    gtk_drawing_area_set_content_width(GTK_DRAWING_AREA(gutter), GUTTER);
    gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(gutter), [](GtkDrawingArea*, cairo_t* cr, int w, int, gpointer data)
        { Editor& self = *static_cast<Editor*>(data); if (self.text_view) self.draw_gutter(cr, w); }, this, nullptr);
    GtkGesture* click = gtk_gesture_click_new();
    g_signal_connect(click, "pressed", G_CALLBACK(+[](GtkGestureClick*, int, double, double y, Editor* self)
    {
        int bx = 0;
        int by = 0;
        GtkTextIter at;
        gtk_text_view_window_to_buffer_coords(GTK_TEXT_VIEW(self->text_view), GTK_TEXT_WINDOW_LEFT, 0, static_cast<int>(y), &bx, &by);
        gtk_text_view_get_line_at_y(GTK_TEXT_VIEW(self->text_view), &at, by, nullptr);
        self->fold(gtk_text_iter_get_line(&at), -1);
    }), this);
    gtk_widget_add_controller(gutter, GTK_EVENT_CONTROLLER(click));
    gtk_text_view_set_gutter(view, GTK_TEXT_WINDOW_LEFT, gutter);

    scroll = gtk_scrolled_window_new();
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(scroll), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(scroll), text_view);
    gtk_widget_set_vexpand(scroll, TRUE);
    gtk_widget_set_hexpand(scroll, TRUE);
    gtk_widget_set_size_request(scroll, 200, 120);
    g_signal_connect_swapped(gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(scroll)), "value-changed", G_CALLBACK(gtk_widget_queue_draw), gutter);
    g_signal_connect_swapped(gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(scroll)), "changed", G_CALLBACK(gtk_widget_queue_draw), gutter);         // long lines were laid out anew

    tabs = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 2);
    GtkWidget* row = gtk_scrolled_window_new();
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(row), GTK_POLICY_EXTERNAL, GTK_POLICY_NEVER);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(row), tabs);
    hint_label = gtk_label_new(""), wrong_label = gtk_label_new("");
    for (GtkWidget* one : {wrong_label, hint_label})
    {
        gtk_label_set_xalign(GTK_LABEL(one), 0);
        gtk_label_set_wrap(GTK_LABEL(one), TRUE);
        gtk_label_set_wrap_mode(GTK_LABEL(one), PANGO_WRAP_WORD_CHAR);
        gtk_label_set_selectable(GTK_LABEL(one), FALSE);
        gtk_widget_add_css_class(one, "m00nny-hint");
    }
    gtk_widget_add_css_class(wrong_label, "m00nny-wrong");
    gtk_widget_set_visible(wrong_label, FALSE);
    mode_label = gtk_label_new("");
    gtk_label_set_xalign(GTK_LABEL(mode_label), 0), gtk_label_set_ellipsize(GTK_LABEL(mode_label), PANGO_ELLIPSIZE_START);
    gtk_widget_add_css_class(mode_label, "m00nny-mode"), gtk_widget_set_visible(mode_label, FALSE);
    vim.say = [this](const std::string& now) { if (text_view) gtk_label_set_text(GTK_LABEL(mode_label), now.c_str()), gtk_widget_set_visible(mode_label, !now.empty()); };
    vim.act = [this](const std::string& what) { if (what[0] != ':') act(what); else if (tell) tell("vim", what.substr(1), 0); };
    GtkWidget* column = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    for (GtkWidget* one : {row, build_find(), scroll, mode_label, wrong_label, hint_label}) gtk_box_append(GTK_BOX(column), one);
    root = gtk_paned_new(GTK_ORIENTATION_HORIZONTAL);
    gtk_paned_set_start_child(GTK_PANED(root), build_side());
    gtk_paned_set_end_child(GTK_PANED(root), column);
    gtk_paned_set_resize_start_child(GTK_PANED(root), FALSE);
    gtk_paned_set_shrink_start_child(GTK_PANED(root), FALSE);
    gtk_paned_set_shrink_end_child(GTK_PANED(root), FALSE);
    gtk_widget_set_vexpand(root, TRUE);
    build_offers();
}

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
