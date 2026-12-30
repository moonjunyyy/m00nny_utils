#include "outline.h"

#ifdef LIBM00NNY_GTK
#include <algorithm>
#include <memory>
#include <sstream>

namespace m00nny::gui {
namespace {

constexpr int INDENT = 14, MOST_LINES = 2000;

int number_of(gpointer object, const char* name) { return GPOINTER_TO_INT(g_object_get_data(G_OBJECT(object), name)); }
void number_on(gpointer object, const char* name, int value) { g_object_set_data(G_OBJECT(object), name, GINT_TO_POINTER(value)); }

std::vector<std::string> parts_of(const std::string& value)
{
    std::vector<std::string> all;
    std::istringstream in(value);
    for (std::string one; std::getline(in, one);) all.push_back(one);
    if (all.empty()) all.emplace_back();
    return all;
}

GtkWidget* label_of(const std::string& text, const char* style = nullptr)
{
    GtkWidget* made = gtk_label_new(text.c_str());
    gtk_label_set_xalign(GTK_LABEL(made), 0);
    if (style) gtk_widget_add_css_class(made, style);
    return made;
}

} // namespace

Outline::Outline()
{
    list = gtk_list_box_new();
    gtk_list_box_set_selection_mode(GTK_LIST_BOX(list), GTK_SELECTION_BROWSE);
    gtk_widget_add_css_class(list, "m00nny-tree");
    g_signal_connect(list, "row-selected", G_CALLBACK(+[](GtkListBox*, GtkListBoxRow* row, Outline* self)
    {
        if (self->quiet || !row) return;
        const auto& node = self->rows[number_of(row, "row")].node;
        if (node.id == self->chosen) return;
        self->chosen = node.id;
        if (self->told) self->told("node", node.id);
    }), this);
    g_signal_connect(list, "row-activated", G_CALLBACK(+[](GtkListBox*, GtkListBoxRow* row, Outline* self)
    {
        const std::size_t at = number_of(row, "row");
        if (at + 1 >= self->rows.size() || self->rows[at + 1].node.depth <= self->rows[at].node.depth) return;
        const std::string id = self->rows[at].node.id;
        if (!self->folded.erase(id)) self->folded.insert(id);
        self->show();
    }), this);
    GtkEventController* keys = gtk_event_controller_key_new();
    g_signal_connect(keys, "key-pressed", G_CALLBACK(+[](GtkEventControllerKey*, guint key, guint, GdkModifierType, Outline* self) -> gboolean
    {
        if ((key != GDK_KEY_Delete && key != GDK_KEY_BackSpace) || self->chosen.empty() || !self->told) return FALSE;
        self->told("remove", self->chosen);
        return TRUE;
    }), this);
    gtk_widget_add_controller(list, keys);

    page = gtk_box_new(GTK_ORIENTATION_VERTICAL, 6);
    gtk_widget_add_css_class(page, "m00nny-form");
    bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    head = label_of("", "heading");
    gtk_widget_set_hexpand(head, TRUE);
    gtk_label_set_ellipsize(GTK_LABEL(head), PANGO_ELLIPSIZE_END);
    gtk_box_append(GTK_BOX(bar), head);
    text = label_of("", "dim-label");
    gtk_label_set_wrap(GTK_LABEL(text), TRUE);
    gtk_label_set_max_width_chars(GTK_LABEL(text), 40);
    grid = gtk_grid_new();
    gtk_grid_set_row_spacing(GTK_GRID(grid), 6), gtk_grid_set_column_spacing(GTK_GRID(grid), 8);
    for (GtkWidget* one : {bar, text, grid}) gtk_box_append(GTK_BOX(page), one);

    const auto scrolled = [](GtkWidget* child)
    {
        GtkWidget* made = gtk_scrolled_window_new();
        gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(made), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
        gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(made), child);
        gtk_widget_set_vexpand(made, TRUE);
        return made;
    };
    tree = scrolled(list), settings = scrolled(page);
    gtk_widget_set_size_request(tree, 200, 100), gtk_widget_set_size_request(settings, 200, 100);
}

void Outline::add_menu(GtkWidget* box, const Node& node)
{
    GtkWidget *button = gtk_menu_button_new(), *popover = gtk_popover_new(), *all = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_menu_button_set_child(GTK_MENU_BUTTON(button), gtk_label_new("+"));
    gtk_menu_button_set_has_frame(GTK_MENU_BUTTON(button), FALSE);
    gtk_menu_button_set_always_show_arrow(GTK_MENU_BUTTON(button), FALSE);
    gtk_widget_add_css_class(button, "m00nny-small");
    for (const auto& [what, name] : node.add)
    {
        GtkWidget* one = gtk_button_new_with_label(name.c_str());
        gtk_button_set_has_frame(GTK_BUTTON(one), FALSE);
        if (GtkWidget* inside = gtk_button_get_child(GTK_BUTTON(one)); GTK_IS_LABEL(inside)) gtk_label_set_xalign(GTK_LABEL(inside), 0);
        g_object_set_data_full(G_OBJECT(one), "what", g_strdup(what.c_str()), g_free);
        g_signal_connect(one, "clicked", G_CALLBACK(+[](GtkButton* b, Outline* self)
        {
            const std::string asked = static_cast<const char*>(g_object_get_data(G_OBJECT(b), "what"));
            gtk_popover_popdown(GTK_POPOVER(gtk_widget_get_ancestor(GTK_WIDGET(b), GTK_TYPE_POPOVER)));
            if (self->told) self->told("add", asked);
        }), this);
        gtk_box_append(GTK_BOX(all), one);
    }
    gtk_popover_set_child(GTK_POPOVER(popover), all);
    gtk_menu_button_set_popover(GTK_MENU_BUTTON(button), popover);
    gtk_box_append(GTK_BOX(box), button);
}

void Outline::nodes(const std::vector<Node>& all, const std::string& which)
{
    quiet = true;
    const bool same = all.size() == rows.size() && std::equal(all.begin(), all.end(), rows.begin(), [](const Node& a, const Row& b)
    { return a.id == b.node.id && a.depth == b.node.depth && a.title == b.node.title && a.add == b.node.add && a.wrong == b.node.wrong; });
    if (!same)
    {
        while (GtkWidget* row = gtk_widget_get_first_child(list)) gtk_list_box_remove(GTK_LIST_BOX(list), row);
        rows.clear();
        for (const Node& node : all)
        {
            Row one{node};
            GtkWidget *box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 5), *title = label_of(node.title, node.wrong ? "m00nny-wrong" : node.depth == 0 ? "heading" : nullptr);
            one.mark = label_of("", "dim-label");
            gtk_widget_set_size_request(one.mark, 12, -1);
            one.note = label_of(node.note, "dim-label");
            gtk_label_set_ellipsize(GTK_LABEL(one.note), PANGO_ELLIPSIZE_END);
            gtk_label_set_xalign(GTK_LABEL(one.note), 1);
            gtk_widget_set_hexpand(one.note, TRUE);
            gtk_widget_set_margin_start(box, INDENT * node.depth + 2);
            for (GtkWidget* w : {one.mark, title, one.note}) gtk_box_append(GTK_BOX(box), w);
            if (!node.add.empty()) add_menu(box, node);
            one.row = gtk_list_box_row_new();
            gtk_list_box_row_set_child(GTK_LIST_BOX_ROW(one.row), box);
            number_on(one.row, "row", static_cast<int>(rows.size()));
            gtk_list_box_append(GTK_LIST_BOX(list), one.row);
            rows.push_back(one);
        }
    }
    else for (std::size_t i = 0; i < all.size(); i++) rows[i].node = all[i], gtk_label_set_text(GTK_LABEL(rows[i].note), all[i].note.c_str());
    chosen = which;
    for (const Row& one : rows)
        if (one.node.id == which) gtk_list_box_select_row(GTK_LIST_BOX(list), GTK_LIST_BOX_ROW(one.row));
    show();
    quiet = false;
}

void Outline::show()
{
    int under = 1000;
    for (std::size_t i = 0; i < rows.size(); i++)
    {
        const Node& node = rows[i].node;
        const bool seen = node.depth <= under, has = i + 1 < rows.size() && rows[i + 1].node.depth > node.depth, shut = folded.count(node.id) > 0;
        gtk_widget_set_visible(rows[i].row, seen);
        gtk_label_set_text(GTK_LABEL(rows[i].mark), has ? (shut ? "\u25b8" : "\u25be") : "");
        if (seen) under = has && shut ? node.depth : 1000;
    }
}

void Outline::commit(std::size_t which, std::size_t part)
{
    if (quiet || which >= held.size()) return;
    Held& one = held[which];
    GtkWidget* widget_ = one.widgets[part];
    std::string now;
    if (GTK_IS_ENTRY(widget_)) now = gtk_editable_get_text(GTK_EDITABLE(widget_));
    else if (GTK_IS_DROP_DOWN(widget_)) { const guint at = gtk_drop_down_get_selected(GTK_DROP_DOWN(widget_)); now = at < one.setting.choices.size() ? one.setting.choices[at] : ""; }
    else if (GTK_IS_SWITCH(widget_)) now = gtk_switch_get_active(GTK_SWITCH(widget_)) ? "1" : "0";
    if (now == one.values[part]) return;
    one.values[part] = now;
    std::string all = one.setting.name;
    for (const std::string& value : one.values) all += "\n" + value;
    if (told) told("field", all);
}

GtkWidget* Outline::entry(std::size_t which, std::size_t part, int width)
{
    GtkWidget* made = gtk_entry_new();
    gtk_editable_set_width_chars(GTK_EDITABLE(made), width), gtk_editable_set_max_width_chars(GTK_EDITABLE(made), width);
    gtk_widget_set_hexpand(made, TRUE);
    number_on(made, "which", static_cast<int>(which)), number_on(made, "part", static_cast<int>(part));
    g_signal_connect(made, "activate", G_CALLBACK(+[](GtkEntry* e, Outline* self) { self->commit(number_of(e, "which"), number_of(e, "part")); }), this);
    GtkEventController* focus = gtk_event_controller_focus_new();
    g_signal_connect(focus, "leave", G_CALLBACK(+[](GtkEventControllerFocus* f, Outline* self)
    {
        GtkWidget* e = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(f));
        self->commit(number_of(e, "which"), number_of(e, "part"));
    }), this);
    gtk_widget_add_controller(made, focus);
    return made;
}

void Outline::fill(Held& one)
{
    const std::vector<std::string> values = parts_of(one.setting.value);
    one.values.assign(one.widgets.size(), "");
    for (std::size_t i = 0; i < one.widgets.size(); i++)
    {
        const std::string value = i < values.size() ? values[i] : "";
        one.values[i] = value;
        GtkWidget* w = one.widgets[i];
        if (GTK_IS_ENTRY(w))
        {
            if (gtk_editable_get_text(GTK_EDITABLE(w)) != value) gtk_editable_set_text(GTK_EDITABLE(w), value.c_str());
            const std::vector<std::string> usual = parts_of(one.setting.usual);
            gtk_entry_set_placeholder_text(GTK_ENTRY(w), i < usual.size() ? usual[i].c_str() : "");
        }
        else if (GTK_IS_DROP_DOWN(w))
        {
            const auto at = std::find(one.setting.choices.begin(), one.setting.choices.end(), value);
            gtk_drop_down_set_selected(GTK_DROP_DOWN(w), at == one.setting.choices.end() ? GTK_INVALID_LIST_POSITION : static_cast<guint>(at - one.setting.choices.begin()));
        }
        else if (GTK_IS_SWITCH(w)) gtk_switch_set_active(GTK_SWITCH(w), value == "1");
        else if (GTK_IS_LABEL(w)) gtk_label_set_text(GTK_LABEL(w), value.c_str());
    }
}

void Outline::form(const std::string& title, const std::string& said, const std::vector<Setting>& all)
{
    std::string now = title;
    for (const Setting& one : all) { now += "\n" + one.name + "\t" + one.kind + "\t" + one.label + "\t" + one.unit; for (const std::string& word : one.words) now += "\t" + word; }
    quiet = true;
    gtk_label_set_text(GTK_LABEL(head), title.c_str());
    gtk_label_set_text(GTK_LABEL(text), said.c_str());
    gtk_widget_set_visible(text, !said.empty());
    if (now == signature)
    {
        for (std::size_t i = 0; i < all.size(); i++) held[i].setting = all[i], fill(held[i]);
        quiet = false;
        return;
    }
    signature = now;
    while (GtkWidget* child = gtk_widget_get_first_child(grid)) gtk_grid_remove(GTK_GRID(grid), child);
    held.assign(all.size(), {});
    for (std::size_t i = 0; i < all.size(); i++)
    {
        Held& one = held[i];
        one.setting = all[i];
        const Setting& s = one.setting;
        const int line = static_cast<int>(i);
        if (s.kind == "section") { GtkWidget* made = label_of(s.label, "heading"); gtk_widget_set_margin_top(made, i ? 10 : 0); gtk_grid_attach(GTK_GRID(grid), made, 0, line, 3, 1); continue; }
        if (s.kind == "prose")                  // to be read, as wide as the form
        {
            GtkWidget* made = label_of(s.label, "dim-label");
            gtk_label_set_wrap(GTK_LABEL(made), TRUE), gtk_label_set_max_width_chars(GTK_LABEL(made), 40), gtk_widget_set_margin_top(made, 10);
            gtk_grid_attach(GTK_GRID(grid), made, 0, line, 3, 1);
            continue;
        }
        if (s.kind == "button")
        {
            GtkWidget* made = gtk_button_new_with_label(s.label.c_str());
            if (const std::size_t end = s.label.find('\n'); end != std::string::npos)        // a word, and under it what it does: one of a list
            {
                GtkWidget* said = gtk_button_get_child(GTK_BUTTON(made));
                char* marked = g_markup_printf_escaped("<b>%s</b>\n<small>%s</small>", s.label.substr(0, end).c_str(), s.label.substr(end + 1).c_str());
                gtk_label_set_markup(GTK_LABEL(said), marked);
                g_free(marked);
                gtk_label_set_wrap(GTK_LABEL(said), TRUE), gtk_label_set_max_width_chars(GTK_LABEL(said), 40), gtk_label_set_xalign(GTK_LABEL(said), 0);
                gtk_widget_add_css_class(made, "flat"), gtk_widget_set_hexpand(made, TRUE);
            }
            else gtk_widget_set_halign(made, GTK_ALIGN_START);
            if (!s.help.empty()) gtk_widget_set_tooltip_text(made, s.help.c_str());
            g_object_set_data_full(G_OBJECT(made), "name", g_strdup(s.name.c_str()), g_free);
            g_signal_connect(made, "clicked", G_CALLBACK(+[](GtkButton* b, Outline* self) { if (self->told) self->told("field", static_cast<const char*>(g_object_get_data(G_OBJECT(b), "name"))); }), this);
            gtk_grid_attach(GTK_GRID(grid), made, 0, line, 3, 1);
            continue;
        }
        GtkWidget *name = label_of(s.label), *put = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
        gtk_widget_set_valign(name, GTK_ALIGN_CENTER);
        gtk_label_set_wrap(GTK_LABEL(name), TRUE), gtk_label_set_width_chars(GTK_LABEL(name), 9), gtk_label_set_max_width_chars(GTK_LABEL(name), 16);
        gtk_widget_set_hexpand(put, TRUE), gtk_widget_set_valign(put, GTK_ALIGN_CENTER);
        if (s.kind == "choice")
        {
            std::vector<const char*> words;
            for (const std::string& word : s.words.size() == s.choices.size() ? s.words : s.choices) words.push_back(word.c_str());
            words.push_back(nullptr);
            GtkWidget* made = gtk_drop_down_new_from_strings(words.data());
            number_on(made, "which", line), number_on(made, "part", 0);
            gtk_widget_set_hexpand(made, TRUE), gtk_widget_set_size_request(made, 60, -1);
            one.widgets.push_back(made);
            g_signal_connect(made, "notify::selected", G_CALLBACK(+[](GObject* w, GParamSpec*, Outline* self) { self->commit(number_of(w, "which"), number_of(w, "part")); }), this);
        }
        else if (s.kind == "switch")
        {
            GtkWidget* made = gtk_switch_new();
            number_on(made, "which", line), number_on(made, "part", 0);
            gtk_widget_set_halign(made, GTK_ALIGN_START);
            one.widgets.push_back(made);
            g_signal_connect(made, "notify::active", G_CALLBACK(+[](GObject* w, GParamSpec*, Outline* self) { self->commit(number_of(w, "which"), number_of(w, "part")); }), this);
        }
        else if (s.kind == "said")
        {
            GtkWidget* made = label_of("");
            gtk_label_set_wrap(GTK_LABEL(made), TRUE), gtk_label_set_selectable(GTK_LABEL(made), TRUE), gtk_label_set_max_width_chars(GTK_LABEL(made), 26);
            one.widgets.push_back(made);
        }
        else
        {
            const std::size_t parts = s.words.empty() ? 1 : s.words.size();     // the words are what stands before each part
            for (std::size_t p = 0; p < parts; p++) one.widgets.push_back(entry(i, p, parts > 1 ? 5 : 10));
        }
        for (std::size_t p = 0; p < one.widgets.size(); p++)
        {
            if (s.kind != "choice" && p < s.words.size() && !s.words[p].empty()) gtk_box_append(GTK_BOX(put), label_of(s.words[p], "dim-label"));
            gtk_box_append(GTK_BOX(put), one.widgets[p]);
            if (!s.help.empty()) gtk_widget_set_tooltip_text(one.widgets[p], s.help.c_str());
        }
        if (!s.help.empty()) gtk_widget_set_tooltip_text(name, s.help.c_str());
        gtk_grid_attach(GTK_GRID(grid), name, 0, line, 1, 1);
        gtk_grid_attach(GTK_GRID(grid), put, 1, line, 1, 1);
        gtk_grid_attach(GTK_GRID(grid), label_of(s.unit, "dim-label"), 2, line, 1, 1);
        fill(one);
    }
    quiet = false;
}

Log::Log()
{
    view = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(view), FALSE), gtk_text_view_set_cursor_visible(GTK_TEXT_VIEW(view), FALSE), gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(view), GTK_WRAP_WORD_CHAR);
    gtk_text_view_set_left_margin(GTK_TEXT_VIEW(view), 8), gtk_text_view_set_top_margin(GTK_TEXT_VIEW(view), 6);
    GtkTextBuffer* buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(view));
    gtk_text_buffer_create_tag(buffer, "wrong", "foreground", "#d0483f", nullptr);
    gtk_text_buffer_create_tag(buffer, "time", "foreground", "#858b94", nullptr);
    widget = gtk_scrolled_window_new();
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(widget), view);
    gtk_widget_set_vexpand(widget, TRUE);
}

void Log::add(const std::string& line, bool wrong)
{
    GtkTextBuffer* buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(view));
    GtkTextIter end, first;
    if (count++ > MOST_LINES)
    {
        gtk_text_buffer_get_start_iter(buffer, &first), gtk_text_buffer_get_iter_at_line(buffer, &end, 1);
        gtk_text_buffer_delete(buffer, &first, &end);
    }
    GDateTime* now = g_date_time_new_now_local();
    char* clock = g_date_time_format(now, "%H:%M:%S  ");
    gtk_text_buffer_get_end_iter(buffer, &end);
    gtk_text_buffer_insert_with_tags_by_name(buffer, &end, clock, -1, "time", nullptr);
    if (wrong) gtk_text_buffer_insert_with_tags_by_name(buffer, &end, line.c_str(), -1, "wrong", nullptr);
    else gtk_text_buffer_insert(buffer, &end, line.c_str(), -1);
    gtk_text_buffer_insert(buffer, &end, "\n", -1);
    g_free(clock), g_date_time_unref(now);
    GtkTextMark* mark = gtk_text_buffer_create_mark(buffer, nullptr, &end, FALSE);
    gtk_text_view_scroll_mark_onscreen(GTK_TEXT_VIEW(view), mark);
    gtk_text_buffer_delete_mark(buffer, mark);
}

void Log::clear()
{
    gtk_text_buffer_set_text(gtk_text_view_get_buffer(GTK_TEXT_VIEW(view)), "", -1);
    count = 0;
}

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
