#ifndef LIBM00NNY_GUI_PLATFORM_H
#define LIBM00NNY_GUI_PLATFORM_H

#ifdef LIBM00NNY_GTK
#include <gtk/gtk.h>

#include <string>

namespace m00nny::gui {

/* What differs from one system to another. */

/* GTK's dialogs for files read a setting whose description (a GSettings schema) lies in the data folder of GTK. A GTK outside the folders of the
   system (Homebrew, conda, Nix) is not looked for there, and GLib then ends the whole program. So it is looked for beside the GTK that is
   loaded, and described anew where it was never compiled. To be called before gtk_init. */
void find_schemas();

/* Whether a dialog for files may be opened. */
bool has_file_dialogs();

/* The letter that is on the key, where the keyboard is set to Korean: a shortcut is the same key in both. Other keys as they are. */
guint latin(guint key, guint code = 0);

/* How a face is written in CSS: the one that is wanted, before the best of those that this system has. GTK's own choice outside Linux is whatever its
   font library calls "Sans", which is wide and set unevenly there. */
std::string face_of(const std::string& wanted, bool script);

/* Letters lie where they belong, not on whole pixels: what GTK does for coarse screens makes the gaps between them uneven on fine ones. After gtk_init. */
void even_letters();

/* Ctrl, or Command on a Mac. */
inline bool commands(GdkModifierType held) { return held & (GDK_CONTROL_MASK | GDK_META_MASK); }

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
#endif // LIBM00NNY_GUI_PLATFORM_H
