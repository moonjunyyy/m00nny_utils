#include "curves.h"
#include "theme.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace m00nny::gui {

namespace {

constexpr Color COLORS[2][3] = {{{0.12f, 0.31f, 0.47f}, {0.55f, 0.18f, 0.02f}, {0.20f, 0.45f, 0.20f}}, {{0.47f, 0.72f, 0.95f}, {0.98f, 0.62f, 0.38f}, {0.55f, 0.83f, 0.52f}}};      // on light, on dark
constexpr float ON = 6.0f, OFF = 3.0f;   // of a dashed line, in pixels

// Each piece of a line is a box around it; what a pixel gets is how far it is from the piece.
const char* const STROKE_VERTEX = R"(
in vec2 place;
in vec4 piece;
in float along;
uniform vec2 size;
flat out vec4 ends;
flat out float from;
out vec2 here;
void main() {
    ends = piece;
    from = along;
    here = place;
    gl_Position = vec4(2.0 * place.x / size.x - 1.0, 1.0 - 2.0 * place.y / size.y, 0.0, 1.0);
}
)";

const char* const STROKE_FRAGMENT = R"(
flat in vec4 ends;
flat in float from;
in vec2 here;
out vec4 color;
uniform float half_width;
uniform vec2 dash;          // on, off; off 0: a whole line
void main() {
    vec2 d = ends.zw - ends.xy;
    float l = length(d);
    float t = clamp(dot(here - ends.xy, d) / max(l * l, 1e-12), 0.0, 1.0);
    float c = clamp(half_width + 0.5 - distance(here, ends.xy + t * d), 0.0, 1.0);
    if (dash.y > 0.0) {
        float s = mod(from + t * l, dash.x + dash.y);
        c *= clamp(min(s, dash.x - s) + 0.5, 0.0, 1.0);
    }
    color = vec4(c, 0.0, 0.0, 1.0);
}
)";

const char* const FILL_FRAGMENT = R"(
in vec2 uv;
out vec4 color;
uniform sampler2D coverage;
uniform vec4 paint;
void main() {
    float c = texelFetch(coverage, ivec2(uv * vec2(textureSize(coverage, 0))), 0).r * paint.a;
    color = vec4(paint.rgb * c, c);
}
)";

} // namespace

// ── Plot ─────────────────────────────────────────────────────────────────

Color Plot::color(std::size_t index) { return COLORS[theme().dark][index % std::size(COLORS[0])]; }

bool Plot::measure()
{
    constexpr double far = std::numeric_limits<double>::infinity();
    double xl = far, xh = -far, yh = -far, yl = 0.0;
    for (const Curve& curve : curves)
        for (std::size_t i = 0; i < curve.x.size(); i++)
        {
            if (!std::isfinite(curve.x[i]) || !std::isfinite(curve.y[i])) continue;
            xl = std::min(xl, curve.x[i]);
            xh = std::max(xh, curve.x[i]);
            yl = std::min(yl, curve.y[i]);
            yh = std::max(yh, curve.y[i]);
        }
    if (!(xl <= xh)) return false;
    if (xl == xh) { xl -= 0.5; xh += 0.5; }
    x0 = xl, x1 = xh, y0 = yl;
    y1 = yh + 0.06 * (yh > yl ? yh - yl : 1.0);
    return true;
}

std::vector<double> Plot::ticks(double low, double high, int count)
{
    if (!(high > low)) return {low};
    const double raw = (high - low) / count, power = std::pow(10.0, std::floor(std::log10(raw)));
    double step = power;
    for (const double multiple : {2.0, 2.5, 5.0, 10.0})
        if (std::abs(multiple * power - raw) < std::abs(step - raw)) step = multiple * power;
    std::vector<double> all;
    const long last = std::lround(std::floor(high / step + 1e-9));
    for (long i = std::lround(std::ceil(low / step - 1e-9)); i <= last; i++) all.push_back(static_cast<double>(i) * step);
    return all;
}

// ── PlotView ─────────────────────────────────────────────────────────────

void PlotView::line(const std::vector<std::array<float, 2>>& points, float next_thickness, bool next_dash)
{
    thickness = next_thickness;
    dash = next_dash;
    const float reach = thickness * scale / 2 + 1.0f;
    float along = 0.0f;
    for (std::size_t i = 0; i + 1 < points.size(); i++)
    {
        const float ax = points[i][0] * scale, ay = points[i][1] * scale, bx = points[i + 1][0] * scale, by = points[i + 1][1] * scale;
        const float length = std::hypot(bx - ax, by - ay);
        const float ux = length > 0 ? (bx - ax) / length * reach : reach, uy = length > 0 ? (by - ay) / length * reach : 0.0f;
        const float corner[4][2] = {{ax - ux - uy, ay - uy + ux}, {ax - ux + uy, ay - uy - ux},
                                    {bx + ux - uy, by + uy + ux}, {bx + ux + uy, by + uy - ux}};
        for (const int k : {0, 1, 2, 2, 1, 3}) strokes.push_back({corner[k][0], corner[k][1], ax, ay, bx, by, along});
        along += length;
    }
}

void PlotView::paint(const Color& color, float opacity)
{
    if (strokes.empty()) return;
    {   // how much of each pixel the lines cover: the most of any piece, so that joints are not painted twice
        const Framebuffer::Bound bound(*coverage);
        gl::ClearColor(0, 0, 0, 0);
        gl::Clear(gl::COLOR_BUFFER_BIT);
        gl::Enable(gl::BLEND);
        gl::BlendEquation(gl::MAX);
        stroke->use();
        const float size[2] = {static_cast<float>(width), static_cast<float>(height)};
        const float pattern[2] = {ON * scale, dash ? OFF * scale : 0.0f};
        stroke->set("size", size, 2);
        stroke->set("half_width", thickness * scale / 2);
        stroke->set("dash", pattern, 2);
        gl::BindVertexArray(vertices);
        gl::BindBuffer(gl::ARRAY_BUFFER, buffer);
        gl::BufferData(gl::ARRAY_BUFFER, static_cast<std::ptrdiff_t>(strokes.size() * sizeof(Vertex)), strokes.data(), gl::STREAM_DRAW);
        gl::DrawArrays(gl::TRIANGLES, 0, static_cast<int>(strokes.size()));
    }
    gl::BlendEquation(gl::FUNC_ADD);
    gl::BlendFunc(gl::ONE, gl::ONE_MINUS_SRC_ALPHA);
    const float over[4] = {color[0], color[1], color[2], opacity};
    fill->use();
    fill->texture("coverage", 0, coverage->texture);
    fill->set("paint", over, 4);
    gl::BindVertexArray(empty);
    gl::DrawArrays(gl::TRIANGLES, 0, 3);
    gl::BindVertexArray(0);
    gl::Disable(gl::BLEND);
    strokes.clear();
}

void PlotView::draw(const Plot& plot, int next_width, int next_height, float next_scale, const Color& ink)
{
    if (!stroke)
    {
        stroke = std::make_unique<Program>(STROKE_VERTEX, STROKE_FRAGMENT, std::vector<const char*>{"place", "piece", "along"});
        fill = std::make_unique<Program>(FULLSCREEN_VERTEX, FILL_FRAGMENT);
        gl::GenVertexArrays(1, &empty);
        gl::GenVertexArrays(1, &vertices);
        gl::GenBuffers(1, &buffer);
        gl::BindVertexArray(vertices);
        gl::BindBuffer(gl::ARRAY_BUFFER, buffer);
        const struct { int width; std::size_t offset; } parts[] = {{2, offsetof(Vertex, x)}, {4, offsetof(Vertex, ax)}, {1, offsetof(Vertex, along)}};
        for (unsigned i = 0; i < 3; i++)
        {
            gl::EnableVertexAttribArray(i);
            gl::VertexAttribPointer(i, parts[i].width, gl::FLOAT, 0, sizeof(Vertex), reinterpret_cast<const void*>(parts[i].offset));
        }
        gl::BindVertexArray(0);
    }
    gl::ClearColor(0, 0, 0, 0);
    gl::Clear(gl::COLOR_BUFFER_BIT);
    width = next_width, height = next_height, scale = next_scale;
    if (width <= 0 || height <= 0 || plot.curves.empty() || !(plot.right > plot.left)) return;
    if (!coverage || coverage->width != width || coverage->height != height)
    {
        coverage.reset();
        coverage = std::make_unique<Framebuffer>(width, height, gl::R8, gl::RED);
    }
    const auto sharp = [&](float v) { return (std::floor(v * scale) + 0.5f) / scale; };   // a thin line on whole pixels
    for (const double t : Plot::ticks(plot.y0, plot.y1, 4))
        line({{plot.left, sharp(plot.py(t))}, {plot.right, sharp(plot.py(t))}}, 1.0f, false);
    paint(ink, 0.12f);
    line({{sharp(plot.left), plot.top}, {sharp(plot.left), sharp(plot.bottom)}, {plot.right, sharp(plot.bottom)}}, 1.0f, false);
    paint(ink, 1.0f);
    if (plot.marker && *plot.marker >= plot.x0 && *plot.marker <= plot.x1)
    {
        line({{sharp(plot.px(*plot.marker)), plot.top}, {sharp(plot.px(*plot.marker)), plot.bottom}}, 1.0f, false);
        paint(ink, 0.6f);
    }
    for (std::size_t c = 0; c < plot.curves.size(); c++)
    {
        const Curve& curve = plot.curves[c];
        std::vector<std::array<float, 2>> points;
        for (std::size_t i = 0; i <= curve.x.size(); i++)
        {
            if (i < curve.x.size() && std::isfinite(curve.x[i]) && std::isfinite(curve.y[i]))
            {
                points.push_back({plot.px(curve.x[i]), plot.py(curve.y[i])});
                continue;
            }
            line(points, 1.8f, Plot::dashed(c));
            points.clear();
        }
        paint(Plot::color(c), 1.0f);
    }
    gl::check("PlotView.draw");
}

void PlotView::release()
{
    if (!stroke) return;
    stroke.reset();
    fill.reset();
    coverage.reset();
    gl::DeleteBuffers(1, &buffer);
    gl::DeleteVertexArrays(1, &vertices);
    gl::DeleteVertexArrays(1, &empty);
}

} // namespace m00nny::gui
