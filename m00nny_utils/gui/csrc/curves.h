#ifndef LIBM00NNY_GUI_CURVES_H
#define LIBM00NNY_GUI_CURVES_H

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gl.h"

namespace m00nny::gui {

using Color = std::array<float, 3>;

struct Curve
{
    std::vector<double> x, y;       // a value that is not finite breaks the line
    std::string name;
};

/* Curves against one axis. What they span, round ticks, and where a value falls once the frame's place is known. */
struct Plot
{
    std::vector<Curve> curves;
    std::optional<double> marker;   // an x to mark
    double x0 = 0, x1 = 1, y0 = 0, y1 = 1;                    // set by measure
    float left = 0, right = 1, top = 0, bottom = 1;           // the frame in pixels, y downward; set by who lays it out

    bool measure();                 // false when there is nothing to show; the y axis starts at 0 or below
    float px(double x) const { return left + static_cast<float>((x - x0) / (x1 - x0)) * (right - left); }
    float py(double y) const { return bottom - static_cast<float>((y - y0) / (y1 - y0)) * (bottom - top); }
    static std::vector<double> ticks(double low, double high, int count);
    static Color color(std::size_t index);
    static bool dashed(std::size_t index) { return index % 2 == 1; }
};

/* Draws the lines of a plot; the letters are the window's. Over a transparent background, premultiplied. */
class PlotView
{
public:
    // scale: pixels of the target for one of the plot's
    void draw(const Plot& plot, int width, int height, float scale, const Color& ink);
    void release();

private:
    struct Vertex { float x, y, ax, ay, bx, by, along; };
    void line(const std::vector<std::array<float, 2>>& points, float thickness, bool dash);
    void paint(const Color& color, float opacity);

    std::vector<Vertex> strokes;    // of the lines since the last paint
    float thickness = 1.0f, scale = 1.0f;
    int width = 0, height = 0;
    bool dash = false;
    std::unique_ptr<Program> stroke, fill;
    std::unique_ptr<Framebuffer> coverage;
    unsigned vertices = 0, buffer = 0, empty = 0;
};

} // namespace m00nny::gui
#endif // LIBM00NNY_GUI_CURVES_H
