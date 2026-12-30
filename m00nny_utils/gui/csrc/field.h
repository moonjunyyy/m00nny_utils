#ifndef LIBM00NNY_GUI_FIELD_H
#define LIBM00NNY_GUI_FIELD_H

#include <array>
#include <memory>
#include <vector>

#include "gl.h"

namespace m00nny::gui {

/* A real or complex field on a grid, ready for the graphics card: real part, imaginary part, 1 where it is defined. */
struct FieldImage
{
    int width = 0, height = 0;      // the first row is the lowest
    std::vector<float> texels;
    float scale = 1.0f;             // the size that takes the end of the palette when none is given

    // values: rows of T (float or double), `parts` of them a value (2: complex). quantile: which size the scale is.
    template <typename T>
    static std::shared_ptr<const FieldImage> from(const T* values, int width, int height, int parts, double quantile = 0.995);
};

/* Draws one phase of the oscillation of a field, or its size. Its shape is kept; where it is not defined it is solid. */
class FieldView
{
public:
    static constexpr int COLORS = 9;
    bool magnitude = false;
    std::vector<float> colors;      // of the palette, r g b each from low to high; none: those of the theme
    float scale = 0.0f;             // 0: the image's own

    void set(std::shared_ptr<const FieldImage> image);
    void draw(int width, int height, float phase);   // in the current context
    float end() const { return scale > 0 ? scale : image ? image->scale : 1.0f; }   // the value at the end of the palette
    // the part of a width x height view the field takes: left, top, right, bottom in shares of it
    std::array<float, 4> place(int width, int height) const;
    std::array<float, 3> shade(float share) const;                                  // of the palette, 0 .. 1
    // the value where a share of the way across and up is: its size, or with `magnitude` false its real part; NaN where it is solid
    float value(double across, double up) const;
    bool shown() const { return image != nullptr; }
    void release();                                  // the OpenGL objects, in their context

private:
    std::shared_ptr<const FieldImage> image;
    bool stale = false;
    std::unique_ptr<Program> program;
    unsigned texture = 0, vertices = 0;
};

} // namespace m00nny::gui
#endif // LIBM00NNY_GUI_FIELD_H
