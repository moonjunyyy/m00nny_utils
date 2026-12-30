#ifndef LIBM00NNY_GUI_PLATFORM_H
#define LIBM00NNY_GUI_PLATFORM_H

#ifdef LIBM00NNY_GTK
#include <gtk/gtk.h>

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

/* Ctrl, or Command on a Mac. */
inline bool commands(GdkModifierType held) { return held & (GDK_CONTROL_MASK | GDK_META_MASK); }

} // namespace m00nny::gui
#endif // LIBM00NNY_GTK
#endif // LIBM00NNY_GUI_PLATFORM_H
