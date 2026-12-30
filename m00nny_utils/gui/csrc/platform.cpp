#include "platform.h"

#ifdef LIBM00NNY_GTK
#include <string>
#include <vector>
#include <dlfcn.h>
#include <glib/gstdio.h>

#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifndef M00NNY_GTK_PREFIX
#define M00NNY_GTK_PREFIX ""
#endif

namespace m00nny::gui {

namespace {
constexpr const char* WANTED = "org.gtk.gtk4.Settings.FileChooser";

struct Free { void operator()(void* p) const { g_free(p); } };
using Text = std::unique_ptr<char, Free>;

bool there(const std::string& path) { return g_file_test(path.c_str(), G_FILE_TEST_EXISTS); }

// a folder of compiled descriptions that has the one that is wanted
bool holds(const std::string& folder)
{
    if (!there(folder + "/gschemas.compiled")) return false;
    GSettingsSchemaSource* source = g_settings_schema_source_new_from_directory(folder.c_str(), nullptr, TRUE, nullptr);
    if (!source) return false;
    GSettingsSchema* found = g_settings_schema_source_lookup(source, WANTED, FALSE);
    if (found) g_settings_schema_unref(found);
    g_settings_schema_source_unref(source);
    return found != nullptr;
}

// where they may lie, the likeliest first: up from the GTK that is loaded, and from the one it was built against
std::vector<std::string> folders()
{
    std::vector<std::string> from, all;
    Dl_info info;
    if (dladdr(reinterpret_cast<void*>(&gtk_init_check), &info) && info.dli_fname)
    {
        from.push_back(info.dli_fname);
        if (const Text real(realpath(info.dli_fname, nullptr)); real) from.push_back(real.get());       // Homebrew: opt/gtk4/lib is a link into Cellar
    }
    if (*M00NNY_GTK_PREFIX) from.push_back(std::string(M00NNY_GTK_PREFIX) + "/lib/gtk");
    const auto add = [&all](const std::string& share)
    {
        all.push_back(share + "/glib-2.0/schemas");
        if (GDir* each = g_dir_open((share + "/gsettings-schemas").c_str(), 0, nullptr))                // Nix: a folder more for each package
        {
            while (const char* one = g_dir_read_name(each)) all.push_back(share + "/gsettings-schemas/" + one + "/glib-2.0/schemas");
            g_dir_close(each);
        }
    };
    for (std::string at : from)
        for (int up = 0; up < 7; up++)
        {
            const std::size_t cut = at.rfind('/');
            if (cut == std::string::npos || cut == 0) break;
            at.resize(cut);
            add(at + "/share");
        }
    return all;
}

// describes them anew into the user's cache; the folder, or nothing
std::string compiled(const std::string& folder)
{
    const Text into(g_build_filename(g_get_user_cache_dir(), "m00nny", "schemas", nullptr)), known(g_find_program_in_path("glib-compile-schemas"));
    const std::string own = folder.substr(0, folder.rfind("/share/")) + "/bin/glib-compile-schemas", program = there(own) ? own : known ? known.get() : "";
    if (program.empty() || g_mkdir_with_parents(into.get(), 0700)) return "";
    const std::string target = std::string("--targetdir=") + into.get();
    const char* const words[] = {program.c_str(), target.c_str(), folder.c_str(), nullptr};
    int how = 0;
    if (!g_spawn_sync(nullptr, const_cast<char**>(words), nullptr, static_cast<GSpawnFlags>(G_SPAWN_STDOUT_TO_DEV_NULL | G_SPAWN_STDERR_TO_DEV_NULL), nullptr, nullptr, nullptr, nullptr, &how, nullptr)) return "";
    return holds(into.get()) ? into.get() : "";
}
}

void find_schemas()
{
    static bool done = false;
    if (std::exchange(done, true)) return;
    for (const char* const* data = g_get_system_data_dirs(); *data; data++) if (holds(std::string(*data) + "/glib-2.0/schemas")) return;
    if (holds(std::string(g_get_user_data_dir()) + "/glib-2.0/schemas")) return;
    const char* const given = g_getenv("GSETTINGS_SCHEMA_DIR");
    const auto use = [given](const std::string& folder)
        { g_setenv("GSETTINGS_SCHEMA_DIR", (given && *given ? std::string(given) + G_SEARCHPATH_SEPARATOR_S + folder : folder).c_str(), TRUE); };
    if (given)
    {
        const std::unique_ptr<char*, decltype(&g_strfreev)> all(g_strsplit(given, G_SEARCHPATH_SEPARATOR_S, 0), g_strfreev);
        for (char** one = all.get(); *one; one++) if (holds(*one)) return;
    }
    const std::vector<std::string> all = folders();
    for (const std::string& one : all) if (holds(one)) return use(one);
    for (const std::string& one : all)
        if (there(one + "/" + WANTED + ".gschema.xml"))
            if (const std::string made = compiled(one); !made.empty()) return use(made);
}

bool has_file_dialogs()
{
    if (const char* const plain = g_getenv("M00NNY_PLAIN_DIALOGS"); plain && *plain) return false;
    GSettingsSchemaSource* source = g_settings_schema_source_get_default();
    GSettingsSchema* found = source ? g_settings_schema_source_lookup(source, WANTED, TRUE) : nullptr;
    if (found) g_settings_schema_unref(found);
    return found != nullptr;
}

guint latin(guint key, guint code)
{
    if (key < 128) return key;
    // the usual Korean keyboard, of two sets
    static const std::map<gunichar, char> korean = {
        {0x3142, 'q'}, {0x3148, 'w'}, {0x3137, 'e'}, {0x3131, 'r'}, {0x3145, 't'}, {0x315B, 'y'}, {0x3155, 'u'}, {0x3151, 'i'}, {0x3150, 'o'}, {0x3154, 'p'},
        {0x3141, 'a'}, {0x3134, 's'}, {0x3147, 'd'}, {0x3139, 'f'}, {0x314E, 'g'}, {0x3157, 'h'}, {0x3153, 'j'}, {0x314F, 'k'}, {0x3163, 'l'},
        {0x314B, 'z'}, {0x314C, 'x'}, {0x314A, 'c'}, {0x314D, 'v'}, {0x3160, 'b'}, {0x315C, 'n'}, {0x3161, 'm'},
        {0x3143, 'q'}, {0x3149, 'w'}, {0x3138, 'e'}, {0x3132, 'r'}, {0x3146, 't'}, {0x3152, 'o'}, {0x3156, 'p'}, {0x20A9, '`'}};
    if (const auto found = korean.find(gdk_keyval_to_unicode(key)); found != korean.end()) return static_cast<guint>(found->second);
#ifdef __APPLE__
    // of any other script: what is printed on the key of an American keyboard (Carbon's kVK_ANSI_..)
    static const char printed[] = "asdfhgzxcv\0bqweryt123465=97-80]ou[ip\0lj'k;\\,/nm.";
    if (gdk_keyval_to_unicode(key) > 0xFF && code < sizeof printed - 1 && printed[code]) return static_cast<guint>(printed[code]);
#endif
    (void)code;
    return key;
}

std::string face_of(const std::string& wanted, bool script)
{
#ifdef __APPLE__
    static const std::vector<const char*> TEXT = {"Pretendard", "Inter", "SF Pro Text", "SF Pro", "Helvetica Neue"}, CODE = {"JetBrains Mono", "SF Mono", "Menlo", "Monaco"};
#else
    static const std::vector<const char*> TEXT = {"Pretendard", "Inter", "Adwaita Sans", "Cantarell", "Noto Sans", "Noto Sans KR", "Noto Sans CJK KR"},
                                          CODE = {"JetBrains Mono", "Adwaita Mono", "Cascadia Code", "Fira Code", "Noto Sans Mono", "DejaVu Sans Mono"};
#endif
    PangoFontMap* map = pango_cairo_font_map_get_default();
    std::string all;
    const auto add = [&](const std::string& name) { all += (all.empty() ? "\"" : ", \"") + name + "\""; };
    if (!wanted.empty() && wanted.find_first_of("\"\\;{}") == wanted.npos) add(wanted);
    for (const char* one : script ? CODE : TEXT) if (pango_font_map_get_family(map, one)) { add(one); break; }
#ifdef __APPLE__
    add("Apple SD Gothic Neo");
#endif
    return all + (all.empty() ? "" : ", ") + (script ? "monospace" : "sans-serif");
}

void even_letters()
{
    GtkSettings* all = gtk_settings_get_default();
    g_object_set(all, "gtk-hint-font-metrics", FALSE, nullptr);
#ifdef __APPLE__
    g_object_set(all, "gtk-xft-hinting", 0, "gtk-xft-antialias", 1, nullptr);
#endif
}

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
