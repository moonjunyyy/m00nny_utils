#ifndef LIBM00NNY_GUI_THEME_H
#define LIBM00NNY_GUI_THEME_H

#include <array>
#include <string>

namespace m00nny::gui {

/* How all windows of the program look: set by the thread of the window, read by what draws. */
struct Theme
{
    bool dark = false;
    std::string face, script_face;      // of the letters; empty: what this system has

    // colours that a pair stands for: the first on light, the second on dark
    const char* of(const char* light, const char* on_dark) const { return dark ? on_dark : light; }
    std::array<double, 3> of(const std::array<double, 3>& light, const std::array<double, 3>& on_dark) const { return dark ? on_dark : light; }
    std::array<double, 3> plate() const { return of({1, 1, 1}, {0.09, 0.09, 0.10}); }          // under words on the picture
    std::array<double, 3> ink() const { return of({0.12, 0.12, 0.13}, {0.90, 0.90, 0.91}); }
};

inline Theme& theme() { static Theme one; return one; }

} // namespace m00nny::gui
#endif // LIBM00NNY_GUI_THEME_H
