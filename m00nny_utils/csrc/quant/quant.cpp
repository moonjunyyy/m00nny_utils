#include "quant.h"

#include <ATen/Parallel.h>

namespace m00nny {
namespace {
    void check_group(int64_t group, int64_t columns, const char* func_name)
    {
        TORCH_CHECK_VALUE(group > 0 && group % 2 == 0, func_name, ": group is a positive even number of columns, not ",
                          group);
        TORCH_CHECK_VALUE(columns % group == 0, func_name, ": the ", columns, " columns are not groups of ", group);
    }

    // rows, columns of the matrix that codes (rows, columns / 2) and scales (rows, columns / group) stand for
    std::pair<int64_t, int64_t> check_codes(const torch::Tensor& codes, const torch::Tensor& scales, int64_t group,
                                            const char* func_name)
    {
        TORCH_CHECK_VALUE(codes.dim() == 2 && codes.scalar_type() == torch::kUInt8, func_name,
                          ": codes is a uint8 matrix (rows, columns / 2)");
        TORCH_CHECK_VALUE(scales.dim() == 2 && scales.is_floating_point(), func_name,
                          ": scales is a floating matrix (rows, columns / group)");
        const int64_t rows = codes.size(0), columns = codes.size(1) * 2;
        check_group(group, columns, func_name);
        TORCH_CHECK_VALUE(scales.size(0) == rows && scales.size(1) * group == columns, func_name, ": scales of shape ",
                          scales.sizes(), " do not fit codes of shape ", codes.sizes(), " in groups of ", group);
        TORCH_CHECK_VALUE(codes.device() == scales.device(), func_name, ": codes and scales are on different devices");
        return {rows, columns};
    }
}

std::tuple<torch::Tensor, torch::Tensor>
quantize_int4(const torch::Tensor& W, int64_t group, std::optional<torch::ScalarType> scale_dtype)
{
    TORCH_CHECK_VALUE(W.dim() == 2 && W.is_floating_point(), "quantize_int4: W is a floating matrix (rows, columns), "
                      "not of shape ", W.sizes(), " and dtype ", W.scalar_type());
    const int64_t rows = W.size(0), columns = W.size(1);
    check_group(group, columns, "quantize_int4");
    const int64_t groups = columns / group;
    auto X = W.to(torch::kFloat32).reshape({rows, groups, group});
    // m: the group's entry of the largest magnitude (its sign kept); d = m / -8; codes as llama.cpp's
    // quantize_row_q4_0: q = min(15, (int)(x / d + 8.5)), with 1 / d taken as 0 when d = 0
    auto m = X.gather(-1, X.abs().argmax(-1, /*keepdim=*/true));
    auto d = m / -8.0;
    auto inverse = torch::where(d == 0, torch::zeros_like(d), d.reciprocal());
    auto q = (X * inverse + 8.5).floor().clamp(0, 15).to(torch::kUInt8).reshape({rows, columns});
    auto codes = q.slice(1, 0, columns, 2).bitwise_or(q.slice(1, 1, columns, 2).bitwise_left_shift(4));
    auto scales = d.reshape({rows, groups}).to(scale_dtype.value_or(W.scalar_type()));
    return {codes.contiguous(), scales.contiguous()};
}

torch::Tensor
dequantize_int4(const torch::Tensor& codes, const torch::Tensor& scales, int64_t group,
                std::optional<torch::ScalarType> dtype)
{
    auto [rows, columns] = check_codes(codes, scales, group, "dequantize_int4");
    const int64_t groups = columns / group;
    auto q = torch::stack({codes.bitwise_and(15), codes.bitwise_right_shift(4)}, -1)
                 .reshape({rows, groups, group}).to(torch::kFloat32).sub_(8);
    auto out = (q * scales.to(torch::kFloat32).unsqueeze(-1)).reshape({rows, columns});
    return out.to(dtype.value_or(scales.scalar_type()));
}

torch::Tensor
int4_linear(const torch::Tensor& x, const torch::Tensor& codes, const torch::Tensor& scales, int64_t group,
            const std::optional<torch::Tensor>& bias)
{
    auto [rows, columns] = check_codes(codes, scales, group, "int4_linear");
    TORCH_CHECK_VALUE(x.dim() >= 1 && x.size(-1) == columns, "int4_linear: x (*, ", columns, ") for a matrix of ",
                      columns, " columns, not of shape ", x.sizes());
    if (bias)
        TORCH_CHECK_VALUE(bias->dim() == 1 && bias->size(0) == rows, "int4_linear: bias of shape (", rows,
                          ",), not ", bias->sizes());
    if (!x.device().is_cpu() || !codes.device().is_cpu())
    {
        // no kernel of its own off the CPU yet: the matrix is made and multiplied
        return at::linear(x, dequantize_int4(codes, scales, group, x.scalar_type()), bias);
    }
    auto X = x.reshape({-1, columns}).to(torch::kFloat32).contiguous();
    auto C = codes.contiguous();
    auto S = scales.to(torch::kFloat32).contiguous();
    const int64_t M = X.size(0), groups = columns / group, half = group / 2, bytes = columns / 2;
    auto Y = torch::empty({M, rows}, X.options());
    const float* xp = X.data_ptr<float>();
    const uint8_t* cp = C.data_ptr<uint8_t>();
    const float* sp = S.data_ptr<float>();
    float* yp = Y.data_ptr<float>();
    // each row of the matrix: its codes are read once per input row, group by group, inside the product
    at::parallel_for(0, rows, 1, [&](int64_t r0, int64_t r1)
    {
        for (int64_t r = r0; r < r1; ++r)
        {
            const uint8_t* cr = cp + r * bytes;
            const float* sr = sp + r * groups;
            for (int64_t i = 0; i < M; ++i)
            {
                const float* xr = xp + i * columns;
                float acc = 0.f;
                for (int64_t g = 0; g < groups; ++g)
                {
                    const uint8_t* cg = cr + g * half;
                    const float* xg = xr + g * group;
                    float part = 0.f;
                    for (int64_t j = 0; j < half; ++j)
                    {
                        const uint8_t b = cg[j];
                        part += (float(b & 15) - 8.f) * xg[2 * j] + (float(b >> 4) - 8.f) * xg[2 * j + 1];
                    }
                    acc += sr[g] * part;
                }
                yp[i * rows + r] = acc;
            }
        }
    });
    if (bias) Y.add_(bias->to(torch::kFloat32));
    auto sizes = x.sizes().vec();
    sizes.back() = rows;
    return Y.reshape(sizes).to(x.scalar_type());
}
} // namespace m00nny

/*
Python bindings (argument reading and error translation: common/pyarg.h); the work runs without the GIL.
*/

PyObject*
quant_quantize_int4
(PyObject *self, PyObject *args, PyObject *kwds)
{
    const char* keywords[] = {"W", "group", "scale_dtype", NULL};
    PyObject *pyW = nullptr, *py_group = nullptr, *py_scale_dtype = nullptr;
    torch::Tensor W;
    int64_t group;
    std::optional<torch::ScalarType> scale_dtype;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|O$O", (char**)keywords, &pyW, &py_group, &py_scale_dtype)) return NULL;
    if (!m00nny::pyarg::to_tensor(pyW, "W", W)
        || !m00nny::pyarg::to_int(py_group, "group", m00nny::kInt4Group, group)
        || !m00nny::pyarg::to_dtype(py_scale_dtype, "scale_dtype", scale_dtype)) return NULL;
    LIBM00NNY_PY_TRY
    {
        torch::Tensor codes, scales;
        {
            LibM00nnyNoGILScope no_gil;
            std::tie(codes, scales) = m00nny::quantize_int4(W, group, scale_dtype);
        }
        return Py_BuildValue("(NN)", THPVariable_Wrap(codes), THPVariable_Wrap(scales));
    }
    LIBM00NNY_PY_CATCH(NULL)
}

PyObject*
quant_dequantize_int4
(PyObject *self, PyObject *args, PyObject *kwds)
{
    const char* keywords[] = {"codes", "scales", "group", "dtype", NULL};
    PyObject *py_codes = nullptr, *py_scales = nullptr, *py_group = nullptr, *py_dtype = nullptr;
    torch::Tensor codes, scales;
    int64_t group;
    std::optional<torch::ScalarType> dtype;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|O$O", (char**)keywords, &py_codes, &py_scales, &py_group, &py_dtype)) return NULL;
    if (!m00nny::pyarg::to_tensor(py_codes, "codes", codes)
        || !m00nny::pyarg::to_tensor(py_scales, "scales", scales)
        || !m00nny::pyarg::to_int(py_group, "group", m00nny::kInt4Group, group)
        || !m00nny::pyarg::to_dtype(py_dtype, "dtype", dtype)) return NULL;
    LIBM00NNY_PY_TRY
    {
        torch::Tensor out;
        {
            LibM00nnyNoGILScope no_gil;
            out = m00nny::dequantize_int4(codes, scales, group, dtype);
        }
        return THPVariable_Wrap(out);
    }
    LIBM00NNY_PY_CATCH(NULL)
}

PyObject*
quant_int4_linear
(PyObject *self, PyObject *args, PyObject *kwds)
{
    const char* keywords[] = {"x", "codes", "scales", "group", "bias", NULL};
    PyObject *py_x = nullptr, *py_codes = nullptr, *py_scales = nullptr, *py_group = nullptr, *py_bias = nullptr;
    torch::Tensor x, codes, scales;
    int64_t group;
    std::optional<torch::Tensor> bias;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOO|OO", (char**)keywords, &py_x, &py_codes, &py_scales, &py_group, &py_bias)) return NULL;
    if (!m00nny::pyarg::to_tensor(py_x, "x", x)
        || !m00nny::pyarg::to_tensor(py_codes, "codes", codes)
        || !m00nny::pyarg::to_tensor(py_scales, "scales", scales)
        || !m00nny::pyarg::to_int(py_group, "group", m00nny::kInt4Group, group)) return NULL;
    if (m00nny::pyarg::given(py_bias))
    {
        torch::Tensor b;
        if (!m00nny::pyarg::to_tensor(py_bias, "bias", b)) return NULL;
        bias = b;
    }
    LIBM00NNY_PY_TRY
    {
        torch::Tensor out;
        {
            LibM00nnyNoGILScope no_gil;
            out = m00nny::int4_linear(x, codes, scales, group, bias);
        }
        return THPVariable_Wrap(out);
    }
    LIBM00NNY_PY_CATCH(NULL)
}

PyMODINIT_FUNC
PyInit_quant
(void)
{
    PyObject *m;
    m = LibM00nnyCreateModule(&Quant_Module);
    if (m == NULL)
        return NULL;
    return m;
}
