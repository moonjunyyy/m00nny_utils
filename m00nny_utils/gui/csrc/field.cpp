#include "field.h"
#include "theme.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace m00nny::gui {

namespace {

constexpr int KNOTS = 5, PALETTE_SIZE = FieldView::COLORS;
// low .. high, sRGB: the first about a neutral middle for a signed value, the second for a size, from what is behind it to what stands out; the second pair on dark
constexpr float DIVERGING[2][KNOTS][3] =
    {{{0.02f, 0.19f, 0.38f}, {0.26f, 0.58f, 0.76f}, {0.97f, 0.97f, 0.97f}, {0.84f, 0.38f, 0.30f}, {0.40f, 0.00f, 0.12f}},
     {{0.62f, 0.82f, 1.00f}, {0.18f, 0.47f, 0.70f}, {0.11f, 0.11f, 0.12f}, {0.72f, 0.28f, 0.20f}, {1.00f, 0.74f, 0.66f}}};
constexpr float SEQUENTIAL[2][KNOTS][3] =
    {{{0.99f, 0.98f, 0.94f}, {0.99f, 0.80f, 0.54f}, {0.93f, 0.45f, 0.32f}, {0.60f, 0.16f, 0.42f}, {0.17f, 0.05f, 0.27f}},
     {{0.09f, 0.08f, 0.13f}, {0.42f, 0.13f, 0.40f}, {0.84f, 0.34f, 0.32f}, {0.99f, 0.73f, 0.45f}, {0.99f, 0.97f, 0.88f}}};
constexpr float SOLID[2][3] = {{0.25f, 0.25f, 0.27f}, {0.45f, 0.46f, 0.50f}}, BACKGROUND[2][3] = {{1.0f, 1.0f, 1.0f}, {0.11f, 0.11f, 0.12f}};

const char* const FRAGMENT = R"(
in vec2 uv;
out vec4 color;
uniform sampler2D field;
uniform vec2 box_low, box_high;
uniform vec3 palette[9];
uniform vec3 solid, background;
uniform float scale, phase;
uniform int magnitude;

vec3 at(ivec2 p) { return texelFetch(field, clamp(p, ivec2(0), textureSize(field, 0) - 1), 0).rgb; }

void main() {
    vec2 q = (uv - box_low) / (box_high - box_low);
    if (any(lessThan(q, vec2(0.0))) || any(greaterThan(q, vec2(1.0)))) { color = vec4(background, 1.0); return; }
    vec2 p = q * vec2(textureSize(field, 0)) - 0.5;
    ivec2 i = ivec2(floor(p));
    vec2 f = p - vec2(i);
    vec3 v = mix(mix(at(i), at(i + ivec2(1, 0)), f.x), mix(at(i + ivec2(0, 1)), at(i + ivec2(1, 1)), f.x), f.y);
    vec2 z = v.xy / max(v.z, 1e-6);
    float s = magnitude != 0 ? length(z) / scale : 0.5 + 0.5 * (z.x * cos(phase) + z.y * sin(phase)) / scale;
    s = clamp(s, 0.0, 1.0) * 8.0;
    int k = min(int(s), 7);
    vec3 shade = mix(palette[k], palette[k + 1], s - float(k));
    color = vec4(mix(solid, shade, smoothstep(0.35, 0.65, v.z)), 1.0);
}
)";

} // namespace

template <typename T>
std::shared_ptr<const FieldImage> FieldImage::from(const T* values, int width, int height, int parts, double quantile)
{
    auto image = std::make_shared<FieldImage>();
    image->width = width;
    image->height = height;
    const std::size_t count = static_cast<std::size_t>(width) * height;
    image->texels.assign(count * 3, 0.0f);
    std::vector<float> sizes;
    sizes.reserve(count);
    for (std::size_t i = 0; i < count; i++)
    {
        const double re = values[i * parts], im = parts == 2 ? static_cast<double>(values[i * parts + 1]) : 0.0;
        if (!std::isfinite(re) || !std::isfinite(im)) continue;
        image->texels[i * 3] = static_cast<float>(re);
        image->texels[i * 3 + 1] = static_cast<float>(im);
        image->texels[i * 3 + 2] = 1.0f;
        sizes.push_back(static_cast<float>(std::hypot(re, im)));
    }
    if (!sizes.empty())
    {
        const auto at = sizes.begin() + static_cast<std::ptrdiff_t>(std::llround(quantile * (sizes.size() - 1)));
        std::nth_element(sizes.begin(), at, sizes.end());
        if (*at > 0) image->scale = *at;
    }
    return image;
}

template std::shared_ptr<const FieldImage> FieldImage::from<float>(const float*, int, int, int, double);
template std::shared_ptr<const FieldImage> FieldImage::from<double>(const double*, int, int, int, double);

void FieldView::set(std::shared_ptr<const FieldImage> next)
{
    image = std::move(next);
    stale = true;
}

void FieldView::draw(int width, int height, float phase)
{
    if (!program)
    {
        program = std::make_unique<Program>(FULLSCREEN_VERTEX, FRAGMENT);
        gl::GenVertexArrays(1, &vertices);
        gl::GenTextures(1, &texture);
        gl::BindTexture(gl::TEXTURE_2D, texture);
        // not filtered by the card (ES 3.0 cannot, for 32-bit floats): the shader mixes texels
        for (const unsigned filter : {gl::TEXTURE_MIN_FILTER, gl::TEXTURE_MAG_FILTER})
            gl::TexParameteri(gl::TEXTURE_2D, filter, gl::NEAREST);
        for (const unsigned wrap : {gl::TEXTURE_WRAP_S, gl::TEXTURE_WRAP_T})
            gl::TexParameteri(gl::TEXTURE_2D, wrap, gl::CLAMP_TO_EDGE);
        stale = image != nullptr;
    }
    const bool dark = theme().dark;
    gl::ClearColor(BACKGROUND[dark][0], BACKGROUND[dark][1], BACKGROUND[dark][2], 1.0f);
    gl::Clear(gl::COLOR_BUFFER_BIT);
    if (!image || width <= 0 || height <= 0) return;
    if (stale)
    {
        int most = 0;
        gl::GetIntegerv(gl::MAX_TEXTURE_SIZE, &most);
        if (std::max(image->width, image->height) > most)
            throw std::runtime_error("a field of " + std::to_string(image->width) + " x " + std::to_string(image->height)
                                     + " is over the driver's limit of " + std::to_string(most));
        gl::BindTexture(gl::TEXTURE_2D, texture);
        gl::PixelStorei(gl::UNPACK_ALIGNMENT, 4);
        gl::TexImage2D(gl::TEXTURE_2D, 0, gl::RGB32F, image->width, image->height, 0, gl::RGB, gl::FLOAT, image->texels.data());
        stale = false;
    }
    const std::array<float, 4> box = place(width, height);
    const float low[2] = {box[0], 1 - box[3]}, high[2] = {box[2], 1 - box[1]};
    program->use();
    program->texture("field", 0, texture);
    program->set("box_low", low, 2);
    program->set("box_high", high, 2);
    float palette[PALETTE_SIZE][3];
    for (int k = 0; k < PALETTE_SIZE; k++) { const std::array<float, 3> one = shade(static_cast<float>(k) / (PALETTE_SIZE - 1)); std::copy(one.begin(), one.end(), palette[k]); }
    program->set("palette", palette[0], 3, PALETTE_SIZE);
    program->set("solid", SOLID[dark], 3);
    program->set("background", BACKGROUND[dark], 3);
    program->set("scale", end());
    program->set("phase", phase);
    program->set("magnitude", static_cast<int>(magnitude));
    gl::BindVertexArray(vertices);
    gl::DrawArrays(gl::TRIANGLES, 0, 3);
    gl::BindVertexArray(0);
    gl::check("FieldView.draw");
}

float FieldView::value(double across, double up) const
{
    if (!image || !(across >= 0 && across < 1 && up >= 0 && up < 1)) return NAN;
    const std::size_t at = 3 * (static_cast<std::size_t>(up * image->height) * image->width + static_cast<std::size_t>(across * image->width));
    const float *v = image->texels.data() + at;
    return v[2] < 0.5f ? NAN : magnitude ? std::hypot(v[0], v[1]) : v[0];
}

std::array<float, 4> FieldView::place(int width, int height) const
{
    if (!image || width <= 0 || height <= 0) return {0, 0, 1, 1};
    const float ratio = (static_cast<float>(image->width) / image->height) / (static_cast<float>(width) / height);
    const float w = std::min(1.0f, ratio), h = std::min(1.0f, 1.0f / ratio);
    return {(1 - w) / 2, (1 - h) / 2, (1 + w) / 2, (1 + h) / 2};
}

std::array<float, 3> FieldView::shade(float share) const
{
    const bool own = colors.size() == 3 * PALETTE_SIZE;
    const float (*palette)[3] = own ? reinterpret_cast<const float (*)[3]>(colors.data()) : (magnitude ? SEQUENTIAL : DIVERGING)[theme().dark];
    const int last = (own ? PALETTE_SIZE : KNOTS) - 1;
    const float s = std::clamp(share, 0.0f, 1.0f) * last;
    const int k = std::min(static_cast<int>(s), last - 1);
    std::array<float, 3> color;
    for (int c = 0; c < 3; c++) color[c] = palette[k][c] + (palette[k + 1][c] - palette[k][c]) * (s - k);
    return color;
}

void FieldView::release()
{
    if (!program) return;
    program.reset();
    gl::DeleteTextures(1, &texture);
    gl::DeleteVertexArrays(1, &vertices);
}

} // namespace m00nny::gui
