#include "vim.h"

#ifdef LIBM00NNY_GTK
#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

namespace m00nny::gui {

namespace {

std::u32string wide(const char* text)
{
    glong count = 0;
    const std::unique_ptr<gunichar, decltype(&g_free)> all(g_utf8_to_ucs4_fast(text, -1, &count), g_free);
    return std::u32string(all.get(), all.get() + count);
}

std::string narrow(const std::u32string& text)
{
    std::string all;
    for (const char32_t c : text) { char one[8]; all.append(one, static_cast<std::size_t>(g_unichar_to_utf8(c, one))); }
    return all;
}

int kind(char32_t c, bool big)      // of a word: 0 space, 1 letters, 2 signs
{
    if (g_unichar_isspace(c)) return 0;
    return big || g_unichar_isalnum(c) || c == '_' ? 1 : 2;
}

long size(const std::u32string& t) { return static_cast<long>(t.size()); }
long head(const std::u32string& t, long at) { while (at > 0 && t[static_cast<std::size_t>(at - 1)] != '\n') at--; return at; }
long tail(const std::u32string& t, long at) { while (at < size(t) && t[static_cast<std::size_t>(at)] != '\n') at++; return at; }
long first(const std::u32string& t, long at)     // that is no space, on the line
{
    long i = head(t, at);
    while (i < size(t) && (t[static_cast<std::size_t>(i)] == ' ' || t[static_cast<std::size_t>(i)] == '\t')) i++;
    return i;
}
long down(const std::u32string& t, long at, long count)        // the head of another line, the last where there is none
{
    long h = head(t, at);
    for (; count > 0; count--) { const long e = tail(t, h); if (e >= size(t)) break; h = e + 1; }
    for (; count < 0; count++) { if (h == 0) break; h = head(t, h - 1); }
    return h;
}

} // namespace

Vim::Text Vim::text(GtkTextBuffer* b)
{
    GtkTextIter a, z;
    gtk_text_buffer_get_bounds(b, &a, &z);
    const std::unique_ptr<char, decltype(&g_free)> all(gtk_text_buffer_get_text(b, &a, &z, TRUE), g_free);
    return wide(all.get());
}

long Vim::cursor(GtkTextBuffer* b)
{
    GtkTextIter at;
    gtk_text_buffer_get_iter_at_mark(b, &at, gtk_text_buffer_get_insert(b));
    return gtk_text_iter_get_offset(&at);
}

void Vim::put(GtkTextBuffer* b, long at, const Text& what)
{
    GtkTextIter i;
    gtk_text_buffer_get_iter_at_offset(b, &i, static_cast<int>(at));
    gtk_text_buffer_insert(b, &i, narrow(what).c_str(), -1);
}

void Vim::cut(GtkTextBuffer* b, long from, long to)
{
    GtkTextIter a, z;
    gtk_text_buffer_get_iter_at_offset(b, &a, static_cast<int>(from));
    gtk_text_buffer_get_iter_at_offset(b, &z, static_cast<int>(to));
    gtk_text_buffer_delete(b, &a, &z);
}

void Vim::go(GtkTextView* view, long to)
{
    GtkTextBuffer* b = gtk_text_view_get_buffer(view);
    const Text t = text(b);
    to = std::clamp(to, 0L, size(t));
    if (mode != INSERT && to == tail(t, to) && to > head(t, to)) to--;          // on a letter, not after the last
    GtkTextIter at;
    if (mode == VISUAL || mode == LINES)
    {
        GtkTextIter other;
        const bool on = to >= anchor;           // both ends are in it
        const long a = mode == LINES ? on ? head(t, anchor) : std::min(size(t), tail(t, anchor) + 1) : on ? anchor : std::min(size(t), anchor + 1);
        gtk_text_buffer_get_iter_at_offset(b, &other, static_cast<int>(a));
        gtk_text_buffer_get_iter_at_offset(b, &at, static_cast<int>(to));
        gtk_text_buffer_select_range(b, &at, &other);
    }
    else
    {
        gtk_text_buffer_get_iter_at_offset(b, &at, static_cast<int>(to));
        gtk_text_buffer_place_cursor(b, &at);
    }
    gtk_text_view_scroll_mark_onscreen(view, gtk_text_buffer_get_insert(b));
}

void Vim::enter(GtkTextView* view, Mode next)
{
    mode = next;
    gtk_text_view_set_overwrite(view, is_on && mode != INSERT);                 // the cursor is a block then
    if (mode == INSERT) begun = cursor(gtk_text_view_get_buffer(view));
    tell();
}

void Vim::tell()
{
    if (!say) return;
    if (!is_on) return say("");
    if (asked) return say(narrow(Text(1, asked) + line));
    static const char* const names[] = {"NORMAL", "INSERT", "VISUAL", "V-LINE"};
    say(std::string(names[mode]) + (typed.empty() ? "" : "   " + narrow(typed)));
}

void Vim::turn(GtkTextView* view, bool next)
{
    is_on = next, typed.clear(), asked = 0;
    enter(view, NORMAL);
}

void Vim::again(GtkTextView* view) { if (is_on) typed.clear(), asked = 0, enter(view, NORMAL); }

// ── where a motion leads ──

Vim::Reach Vim::round(const Text& t, long at, char32_t what, bool around) const
{
    Reach r;
    const auto c = [&](long i) { return t[static_cast<std::size_t>(i)]; };
    if (what == 'w' || what == 'W')
    {
        if (at >= size(t) || c(at) == '\n') return r;
        const int k = kind(c(at), what == 'W');
        long a = at, z = at;
        while (a > 0 && c(a - 1) != '\n' && kind(c(a - 1), what == 'W') == k) a--;
        while (z < size(t) && c(z) != '\n' && kind(c(z), what == 'W') == k) z++;
        if (around)
        {
            const long was = z;
            while (z < size(t) && c(z) != '\n' && kind(c(z), false) == 0) z++;
            if (z == was) while (a > 0 && c(a - 1) != '\n' && kind(c(a - 1), false) == 0) a--;
        }
        r.from = a, r.to = z, r.fine = true;
        return r;
    }
    if (what == '"' || what == '\'')
    {
        const long h = head(t, at), e = tail(t, at);
        std::vector<long> all;
        for (long i = h; i < e; i++) if (c(i) == what) all.push_back(i);
        for (std::size_t i = 0; i + 1 < all.size(); i += 2)
            if (at <= all[i + 1]) { r.from = all[i] + !around, r.to = all[i + 1] + around, r.fine = true; return r; }
        return r;
    }
    if (what == 'p')
    {
        const auto empty = [&](long h) { return tail(t, h) == h; };
        long a = head(t, at), z = a;
        const bool is = empty(a);
        while (a > 0 && empty(head(t, a - 1)) == is) a = head(t, a - 1);
        while (tail(t, z) < size(t) && empty(tail(t, z) + 1) == is) z = tail(t, z) + 1;
        if (around) while (tail(t, z) < size(t) && empty(tail(t, z) + 1) != is) z = tail(t, z) + 1;
        r.from = a, r.to = z, r.lines = r.fine = true;
        return r;
    }
    static const std::u32string ins = U"([{<", outs = U")]}>";
    std::size_t k = ins.find(what);
    if (k == ins.npos) k = outs.find(what);
    if (what == 'b') k = 0;
    if (what == 'B') k = 2;
    if (k == ins.npos) return r;
    long a = at, z = at, deep = 0;
    for (; a >= 0; a--) if (a < size(t)) { if (c(a) == outs[k] && a != at) deep++; else if (c(a) == ins[k] && deep-- == 0) break; }
    if (a < 0) return r;
    for (z = a + 1, deep = 0; z < size(t); z++) { if (c(z) == ins[k]) deep++; else if (c(z) == outs[k] && deep-- == 0) break; }
    if (z >= size(t)) return r;
    r.from = a + !around, r.to = z + around, r.fine = true;
    return r;
}

// `keys` from i on are a motion; i goes past it. to < 0: more keys are needed.
Vim::Reach Vim::reach(const Text& t, long at, const Text& keys, std::size_t& i, long count, bool counted, bool working)
{
    Reach r;
    const auto c = [&](long p) { return t[static_cast<std::size_t>(p)]; };
    const auto more = [&] { r.to = -1; return r; };
    if (i >= keys.size()) return more();
    const char32_t k = keys[i++];
    const long n = size(t), h = head(t, at), e = tail(t, at);
    const auto to = [&](long p, bool lines = false, bool with = false) { r.to = std::clamp(p, 0L, n), r.lines = lines, r.with = with, r.fine = true; return r; };
    const auto column = [&](long line) { return std::min(line + (ended ? n : want < 0 ? at - h : want), std::max(line, tail(t, line) - (mode == INSERT ? 0 : 1))); };
    switch (k)
    {
    case 'h': return to(std::max(h, at - count));
    case 'l': case ' ': return to(std::min(e, at + count));
    case '0': return to(h);
    case '^': case '_': return to(first(t, at));
    case '$': return to(std::max(h, tail(t, down(t, at, count - 1)) - 1), false, true);
    case '|': return to(std::min(e, h + count - 1));
    case 'j': case 'k':
    {
        const long line = down(t, at, k == 'j' ? count : -count);
        if (line == h && working) return r;
        const long there = column(line);
        return to(there, true);
    }
    case '+': return to(first(t, down(t, at, count)), true);
    case '-': return to(first(t, down(t, at, -count)), true);
    case 'G': return to(first(t, counted ? down(t, 0, count - 1) : head(t, n)), true);
    case 'g':
        if (i >= keys.size()) return more();
        if (keys[i++] != 'g') return r;
        return to(first(t, down(t, 0, counted ? count - 1 : 0)), true);
    case 'w': case 'W':
    {
        long p = at;
        for (long m = 0; m < count && p < n; m++)
        {
            const int was = kind(c(p), k == 'W');
            if (was) while (p < n && kind(c(p), k == 'W') == was) p++;
            while (p < n && kind(c(p), false) == 0 && !(c(p) == '\n' && p + 1 < n && c(p + 1) == '\n' && p != at)) { if (working && m == count - 1 && c(p) == '\n') break; p++; }
        }
        return to(p);
    }
    case 'b': case 'B':
    {
        long p = at;
        for (long m = 0; m < count && p > 0; m++)
        {
            p--;
            while (p > 0 && kind(c(p), false) == 0) p--;
            while (p > 0 && kind(c(p - 1), k == 'B') == kind(c(p), k == 'B')) p--;
        }
        return to(p);
    }
    case 'e': case 'E':
    {
        long p = at;
        for (long m = 0; m < count && p + 1 < n; m++)
        {
            p++;
            while (p + 1 < n && kind(c(p), false) == 0) p++;
            while (p + 1 < n && kind(c(p + 1), k == 'E') == kind(c(p), k == 'E')) p++;
        }
        return to(p, false, true);
    }
    case '{': case '}':
    {
        long line = h;
        for (long m = 0; m < count; m++)
            do
            {
                const long next = down(t, line, k == '}' ? 1 : -1);
                if (next == line) { line = k == '}' ? n : 0; break; }
                line = next;
            }
            while (line < n && tail(t, line) != line);
        return to(line);
    }
    case 'f': case 'F': case 't': case 'T': case ';': case ',':
    {
        char32_t way = k;
        if (k == ';' || k == ',')
        {
            if (!find_way) return r;
            way = k == ';' ? find_way : find_way == 'f' ? 'F' : find_way == 'F' ? 'f' : find_way == 't' ? 'T' : 't';
        }
        else
        {
            if (i >= keys.size()) return more();
            find_way = k, find_what = keys[i++];
        }
        const bool on = way == 'f' || way == 't', before = way == 't' || way == 'T';
        long p = at + (before && k != way ? (on ? 1 : -1) : 0);
        for (long m = 0; m < count; m++)
        {
            do p += on ? 1 : -1; while (p >= h && p < e && c(p) != find_what);
            if (p < h || p >= e) return r;
        }
        return to(before ? p + (on ? -1 : 1) : p, false, on);
    }
    case '%':
    {
        static const std::u32string all = U"([{)]}";
        long p = at;
        while (p < e && all.find(c(p)) == all.npos) p++;
        if (p >= e) return r;
        const std::size_t which = all.find(c(p));
        const char32_t one = all[which], other = all[(which + 3) % 6];
        long deep = 0;
        for (long q = p; q >= 0 && q < n; q += which < 3 ? 1 : -1)
        {
            if (c(q) == one) deep++;
            if (c(q) == other && --deep == 0) return to(q, false, true);
        }
        return r;
    }
    case 'i': case 'a':
        if (!working && mode != VISUAL) return r;
        if (i >= keys.size()) return more();
        return round(t, at, keys[i++], k == 'a');
    }
    return r;
}

// ── what is done ──

void Vim::work(GtkTextView* view, char32_t what, long from, long to, bool lines)
{
    GtkTextBuffer* b = gtk_text_view_get_buffer(view);
    Text t = text(b);
    if (from > to) std::swap(from, to);
    if (lines) from = head(t, from), to = tail(t, to);
    if (what == '>' || what == '<' || what == '#' || what == '~')
    {
        if (what == '#')                        // comment: the editor's own way, over what is selected
        {
            GtkTextIter a, z;
            gtk_text_buffer_get_iter_at_offset(b, &a, static_cast<int>(from));
            gtk_text_buffer_get_iter_at_offset(b, &z, static_cast<int>(to));
            gtk_text_buffer_select_range(b, &a, &z);
            if (act) act("comment");
        }
        else if (what == '~')
        {
            Text piece = t.substr(static_cast<std::size_t>(from), static_cast<std::size_t>(to - from));
            for (char32_t& c : piece) c = g_unichar_isupper(c) ? g_unichar_tolower(c) : g_unichar_toupper(c);
            cut(b, from, to), put(b, from, piece);
        }
        else for (long line = head(t, to);; line = head(t, line - 1))
        {
            if (what == '>') { if (tail(t, line) > line) put(b, line, U"    "); }
            else { long in = 0; while (in < 4 && line + in < size(t) && t[static_cast<std::size_t>(line + in)] == ' ') in++; cut(b, line, line + in); }
            if (line <= from) break;
        }
        enter(view, NORMAL);
        return go(view, what == '~' ? from : first(text(b), from));
    }
    kept = t.substr(static_cast<std::size_t>(from), static_cast<std::size_t>(to - from)), whole = lines;
    gdk_clipboard_set_text(gtk_widget_get_clipboard(GTK_WIDGET(view)), narrow(kept + (lines ? U"\n" : U"")).c_str());
    if (what == 'y') { enter(view, NORMAL); return go(view, from); }
    if (lines && what == 'c')                   // the line stays, and how far in it begins
    {
        const long in = first(t, from);
        cut(b, std::min(in, to), to);
        mode = INSERT, go(view, std::min(in, to));
        return enter(view, INSERT);
    }
    if (lines)
    {
        if (to < size(t)) to++;
        else if (from > 0) from--;
    }
    cut(b, from, to);
    mode = what == 'c' ? INSERT : NORMAL;
    t = text(b);
    go(view, lines ? first(t, std::min(from, size(t))) : from);
    enter(view, mode);
}

bool Vim::seek(GtkTextView* view, bool forward, long count)
{
    const Text t = text(gtk_text_view_get_buffer(view));
    long at = cursor(gtk_text_view_get_buffer(view));
    if (sought.empty()) return false;
    for (; count > 0; count--)
    {
        std::size_t p = forward ? t.find(sought, static_cast<std::size_t>(at) + 1) : at > 0 ? t.rfind(sought, static_cast<std::size_t>(at - 1)) : t.npos;
        if (p == t.npos) p = forward ? t.find(sought) : t.rfind(sought);
        if (p == t.npos) return false;
        at = static_cast<long>(p);
    }
    want = -1, ended = false;
    go(view, at);
    return true;
}

void Vim::command(GtkTextView* view, const Text& what)
{
    GtkTextBuffer* b = gtk_text_view_get_buffer(view);
    if (!what.empty() && std::all_of(what.begin(), what.end(), [](char32_t c) { return c >= '0' && c <= '9'; }))
    {
        const Text t = text(b);
        return go(view, first(t, down(t, 0, std::stol(narrow(what)) - 1)));
    }
    const std::size_t all = !what.empty() && what[0] == '%';
    if (what.size() > 2 + all && what[all] == 's' && !g_unichar_isalnum(what[1 + all]))        // s/this/that/g, of the line or with % of all
    {
        const char32_t by = what[1 + all];
        const std::size_t one = 2 + all, two = what.find(by, one);
        if (two == what.npos || two == one) return;
        const std::size_t end = std::min(what.find(by, two + 1), what.size());
        const Text from = what.substr(one, two - one), to = what.substr(two + 1, end - two - 1);
        const bool every = end < what.size() && what.find(U'g', end) != what.npos;
        const Text t = text(b);
        const long at = cursor(b), low = all ? 0 : head(t, at), high = all ? size(t) : tail(t, at);
        std::vector<long> found;
        for (std::size_t p = t.find(from, static_cast<std::size_t>(low)); p != t.npos && static_cast<long>(p + from.size()) <= high;)
        {
            found.push_back(static_cast<long>(p));
            p = every ? p + from.size() : static_cast<std::size_t>(tail(t, static_cast<long>(p)));
            p = t.find(from, p);
        }
        gtk_text_buffer_begin_user_action(b);
        for (std::size_t i = found.size(); i-- > 0;) cut(b, found[i], found[i] + size(from)), put(b, found[i], to);
        gtk_text_buffer_end_user_action(b);
        return go(view, first(text(b), found.empty() ? at : found.back()));
    }
    if (act) act(":" + narrow(what));
}

Vim::Read Vim::run(GtkTextView* view, const Text& all)
{
    GtkTextBuffer* b = gtk_text_view_get_buffer(view);
    const Text t = text(b);
    long at = cursor(b), count = 0;
    std::size_t i = 0;
    const auto number = [&] { while (i < all.size() && ((all[i] >= '1' && all[i] <= '9') || (count && all[i] == '0'))) count = std::min(count * 10 + static_cast<long>(all[i++] - '0'), 100000L); };
    number();
    if (i >= all.size()) return MORE;
    const bool seen = mode == VISUAL || mode == LINES;
    const bool counted = count > 0;
    const long times = std::max(count, 1L), h = head(t, at), e = tail(t, at);
    const char32_t k = all[i];
    const auto change = [&](const auto& what)   // it is one step back, and . does it again
    {
        gtk_text_buffer_begin_user_action(b);
        what();
        gtk_text_buffer_end_user_action(b);
        if (!replaying) last = all;
        want = -1, ended = false;
        return DONE;
    };
    const auto insert = [&](long where) { mode = INSERT, go(view, where), enter(view, INSERT); };
    const long low = std::min(anchor, at), high = std::max(anchor, at);
    if (seen)
    {
        const char32_t to = k == 'x' || k == 'X' ? 'd' : k == 's' ? 'c' : k == 'D' ? 'd' : k == 'C' || k == 'S' || k == 'R' ? 'c' : k == 'Y' ? 'y' : k;
        const bool lines = mode == LINES || k == 'D' || k == 'X' || k == 'C' || k == 'S' || k == 'R' || k == 'Y';
        if (to == 'd' || to == 'c' || to == 'y' || to == '~') return change([&] { work(view, to, low, lines ? high : std::min(high + 1, size(t)), lines); });
        if (to == '>' || to == '<') return change([&] { work(view, to, low, high, true); });
        if (k == 'g' && i + 1 >= all.size()) return MORE;
        if (k == 'g' && all[i + 1] == 'c') return change([&] { work(view, '#', low, high, true); });
        if (k == 'J') { mode = NORMAL; const long n = std::max(1L, static_cast<long>(std::count(t.begin() + low, t.begin() + high, U'\n'))); go(view, low); replaying = true; run(view, wide((std::to_string(n + 1) + "J").c_str())); replaying = false; enter(view, NORMAL); return DONE; }
        if (k == 'p' || k == 'P')
        {
            const Text what = kept;
            const bool of_lines = whole;
            return change([&] { work(view, 'd', low, mode == LINES ? high : std::min(high + 1, size(t)), mode == LINES); put(b, std::min(low, size(text(b))), of_lines ? what + U"\n" : what); go(view, low); });
        }
        if (k == 'o') { const long was = anchor; anchor = at; go(view, was); return DONE; }
        if (k == 'v' || k == 'V')
        {
            const Mode next = k == 'v' ? VISUAL : LINES;
            enter(view, mode == next ? NORMAL : next), go(view, at);
            return DONE;
        }
    }
    else switch (k)
    {
    case 'i': insert(at); if (!replaying) last = all; return DONE;
    case 'I': insert(first(t, at)); if (!replaying) last = all; return DONE;
    case 'a': insert(std::min(e, at + 1)); if (!replaying) last = all; return DONE;
    case 'A': insert(e); if (!replaying) last = all; return DONE;
    case 'o': case 'O':
        return change([&]
        {
            const long in = first(t, at) - h;
            const Text room(static_cast<std::size_t>(in), U' ');
            put(b, k == 'o' ? e : h, k == 'o' ? U"\n" + room : room + U"\n");
            insert(k == 'o' ? e + 1 + in : h + in);
        });
    case 'v': case 'V': anchor = at; enter(view, k == 'v' ? VISUAL : LINES), go(view, at); return DONE;
    case 'x': return at < e ? change([&] { work(view, 'd', at, std::min(e, at + times), false); }) : DONE;
    case 'X': return at > h ? change([&] { work(view, 'd', std::max(h, at - times), at, false); }) : DONE;
    case 's': return change([&] { work(view, 'c', at, std::min(e, at + times), false); });
    case 'D': return change([&] { work(view, 'd', at, e, false); });
    case 'C': return change([&] { work(view, 'c', at, e, false); });
    case 'S': return change([&] { work(view, 'c', at, down(t, at, times - 1), true); });
    case 'Y': work(view, 'y', at, down(t, at, times - 1), true), go(view, at); return DONE;
    case '~': return at < e ? change([&] { const long to = std::min(e, at + times); work(view, '~', at, to, false); go(view, to); }) : DONE;
    case 'r':
        if (i + 1 >= all.size()) return MORE;
        if (at + times > e) return BAD;
        return change([&] { cut(b, at, at + times), put(b, at, Text(static_cast<std::size_t>(times), all[i + 1])), go(view, at + times - 1); });
    case 'J':
        return change([&]
        {
            for (long m = 0; m < std::max(1L, times - 1); m++)
            {
                const Text now = text(b);
                const long end = tail(now, cursor(b));
                if (end >= size(now)) break;
                const long next = first(now, end + 1);
                const bool gap = next < size(now) && now[static_cast<std::size_t>(next)] != '\n' && now[static_cast<std::size_t>(next)] != ')' && end > head(now, end);
                cut(b, end, next);
                if (gap) put(b, end, U" ");
                go(view, end);
            }
        });
    case 'p': case 'P':
        if (kept.empty() && !whole) return DONE;
        return change([&]
        {
            Text what;
            for (long m = 0; m < times; m++) what += whole ? kept + U"\n" : kept;
            if (!whole)
            {
                const long where = k == 'p' ? std::min(e, at + 1) : at;
                put(b, where, what), go(view, where + size(what) - 1);
            }
            else if (k == 'P') put(b, h, what), go(view, first(text(b), h));
            else if (e < size(t)) put(b, e + 1, what), go(view, first(text(b), e + 1));
            else what.pop_back(), put(b, e, U"\n" + what), go(view, first(text(b), e + 1));
        });
    case 'u': for (long m = 0; m < times; m++) if (act) act("undo"); go(view, cursor(b)); return DONE;
    case '.':
    {
        if (last.empty()) return DONE;
        const Text again_ = last;
        replaying = true;
        for (long m = 0; m < times; m++)
        {
            run(view, again_);
            if (mode == INSERT) { const long where = cursor(b); put(b, where, last_insert); mode = NORMAL; go(view, std::max(head(text(b), where), where + size(last_insert) - 1)); enter(view, NORMAL); }
        }
        replaying = false;
        return DONE;
    }
    }
    if (k == 'n' || k == 'N') { seek(view, k == 'n', times); return DONE; }
    if (k == '*' || k == '#')
    {
        const Reach r = round(t, at, 'w', false);
        if (r.fine) sought = t.substr(static_cast<std::size_t>(r.from), static_cast<std::size_t>(r.to - r.from)), seek(view, k == '*', times);
        return DONE;
    }
    if (k == ':' || k == '/') { asked = k, line.clear(); return DONE; }
    char32_t what = 0;
    if (!seen && (k == 'd' || k == 'c' || k == 'y' || k == '>' || k == '<')) what = k, i++;
    else if (!seen && k == 'g')
    {
        if (i + 1 >= all.size()) return MORE;
        if (all[i + 1] == 'c') what = '#', i += 2;
        else if (all[i + 1] == '~') what = '~', i += 2;
    }
    else if (k == 'z') return i + 1 < all.size() ? (gtk_text_view_scroll_to_mark(view, gtk_text_buffer_get_insert(b), 0, TRUE, 0, 0.5), DONE) : MORE;
    if (what)
    {
        const long outer = times;
        const bool had = counted;
        count = 0, number();
        const long both = outer * std::max(count, 1L);
        if (i >= all.size()) return MORE;
        if (all[i] == k || (what == '#' && all[i] == 'c'))
            return down(t, at, both - 1) == h && both > 1 && e >= size(t) ? BAD : what == 'y' ? (work(view, 'y', at, down(t, at, both - 1), true), go(view, at), DONE) : change([&] { work(view, what, at, down(t, at, both - 1), true); });
        const bool word = what == 'c' && (all[i] == 'w' || all[i] == 'W') && at < e && kind(t[static_cast<std::size_t>(at)], false);
        Text keys = all;
        if (word) keys[i] = all[i] == 'w' ? 'e' : 'E';         // cw leaves the space after the word
        long begin = at;
        if (word && (at + 1 >= e || kind(t[static_cast<std::size_t>(at + 1)], all[i] == 'W') != kind(t[static_cast<std::size_t>(at)], all[i] == 'W'))) begin = at - 1;     // it ends here already
        const Reach r = reach(t, begin, keys, i, both, had || count > 0, true);
        if (r.to < 0) return MORE;
        if (!r.fine) return BAD;
        long from = r.from >= 0 ? r.from : at, to = r.to;
        if (r.lines) { if (what == 'y') { work(view, what, from, to, true); return DONE; } return change([&] { work(view, what, from, to, true); }); }
        if (from > to) std::swap(from, to);
        if (r.with) to = std::min(to + 1, size(t));
        if (what == '>' || what == '<' || what == '#') return change([&] { work(view, what, from, std::max(from, to - 1), true); });
        if (what == 'y') { work(view, 'y', from, to, false); return DONE; }
        return change([&] { work(view, what, from, to, false); });
    }
    const Reach r = reach(t, at, all, i, times, counted, false);
    if (r.to < 0) return MORE;
    if (!r.fine) return BAD;
    if (k == 'j' || k == 'k') { if (want < 0) want = at - h; }
    else want = -1, ended = k == '$';
    if (r.from >= 0) { anchor = r.from; if (r.lines) enter(view, LINES); go(view, r.lines ? r.to : std::max(r.from, r.to - 1)); }
    else go(view, r.to);
    return DONE;
}

void Vim::leave_insert(GtkTextView* view)
{
    GtkTextBuffer* b = gtk_text_view_get_buffer(view);
    const Text t = text(b);
    const long at = cursor(b);
    last_insert = begun >= 0 && at > begun ? t.substr(static_cast<std::size_t>(begun), static_cast<std::size_t>(at - begun)) : Text();
    mode = NORMAL, want = -1;
    go(view, at > head(t, at) ? at - 1 : at);
    enter(view, NORMAL);
}

bool Vim::key(GtkTextView* view, guint key, GdkModifierType held)
{
    if (!is_on) return false;
    if (key >= GDK_KEY_Shift_L && key <= GDK_KEY_Hyper_R) return false;
    const bool control = held & GDK_CONTROL_MASK, out = key == GDK_KEY_Escape || (control && (key == GDK_KEY_bracketleft || key == GDK_KEY_c));
    if (mode == INSERT)
    {
        if (!out || (control && key == GDK_KEY_c)) return false;
        leave_insert(view);
        return true;
    }
    GtkTextBuffer* b = gtk_text_view_get_buffer(view);
    if (asked)
    {
        const char32_t c = gdk_keyval_to_unicode(key);
        if (out || (key == GDK_KEY_BackSpace && line.empty())) asked = 0;
        else if (key == GDK_KEY_BackSpace) line.pop_back();
        else if (key == GDK_KEY_Return || key == GDK_KEY_KP_Enter)
        {
            const char32_t was = std::exchange(asked, 0);
            const Text what = line;
            if (was == '/') { if (!what.empty()) sought = what; seek(view, true, 1); }
            else command(view, what);
        }
        else if (c >= ' ' && !control) line += c;
        tell();
        return true;
    }
    if (held & (GDK_META_MASK | GDK_ALT_MASK)) return false;
    if (out)
    {
        const long at = cursor(b);
        typed.clear();
        if (mode != NORMAL) mode = NORMAL, go(view, at);
        enter(view, NORMAL);
        return true;
    }
    if (control)
    {
        if (key == GDK_KEY_r) { if (act) act("redo"); go(view, cursor(b)); return true; }
        if (key == GDK_KEY_d || key == GDK_KEY_u)
        {
            const Text t = text(b);
            const long at = cursor(b);
            go(view, first(t, down(t, at, key == GDK_KEY_d ? 12 : -12)));
            return true;
        }
        return false;
    }
    static const std::map<guint, char32_t> same = {{GDK_KEY_Left, 'h'}, {GDK_KEY_Right, 'l'}, {GDK_KEY_Up, 'k'}, {GDK_KEY_Down, 'j'}, {GDK_KEY_Home, '0'}, {GDK_KEY_End, '$'}, {GDK_KEY_BackSpace, 'h'},
                                                   {GDK_KEY_Delete, 'x'}, {GDK_KEY_Return, '+'}, {GDK_KEY_KP_Enter, '+'}};
    const auto found = same.find(key);
    const char32_t c = found != same.end() ? found->second : gdk_keyval_to_unicode(key);
    if (c < ' ') return key == GDK_KEY_Tab || key == GDK_KEY_ISO_Left_Tab;
    typed += c;
    if (const Text all = typed; run(view, all) != MORE) typed.clear();
    tell();
    return true;
}

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
