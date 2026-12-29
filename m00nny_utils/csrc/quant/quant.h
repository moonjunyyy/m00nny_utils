#ifndef LIBM00NNY_QUANT_H
#define LIBM00NNY_QUANT_H

#include "common/torch_common.h"
#include "common/common.h"
#include "common/macros.h"
#include "common/pyarg.h"

/*
4-bit codes in groups (torch/parallel/representation.py, Int4): a matrix (rows, columns) is held as
  codes  (rows, columns / 2) uint8, two codes a byte, the even column in the low half;
  scales (rows, columns / group), one a group of `group` columns of a row.
The grid of a group is llama.cpp's Q4_0: with m the group's entry of the largest magnitude, d = m / -8; an entry x
is the code q = clamp(round(x / d) + 8, 0, 15), which stands for (q - 8) d (d = 0: every code is 8).
*/
namespace m00nny {
    // Default shared by the C++ functions, their Python bindings and quant/__init__.pyi.
    inline constexpr int64_t kInt4Group = 32;

    std::tuple<torch::Tensor, torch::Tensor>
    quantize_int4(const torch::Tensor& W, int64_t group = kInt4Group,
                  std::optional<torch::ScalarType> scale_dtype = std::nullopt);

    torch::Tensor
    dequantize_int4(const torch::Tensor& codes, const torch::Tensor& scales, int64_t group = kInt4Group,
                    std::optional<torch::ScalarType> dtype = std::nullopt);

    // x (*, columns) times the matrix transposed, plus bias: (*, rows), in x's dtype. On the CPU the codes are
    // read inside the product (no dense matrix is made); on another device the matrix is made and multiplied.
    torch::Tensor
    int4_linear(const torch::Tensor& x, const torch::Tensor& codes, const torch::Tensor& scales,
                int64_t group = kInt4Group, const std::optional<torch::Tensor>& bias = std::nullopt);
}

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus
#define PY_SSIZE_T_CLEAN

PyObject* quant_quantize_int4 (PyObject *self, PyObject *args, PyObject *kwds);
PyObject* quant_dequantize_int4 (PyObject *self, PyObject *args, PyObject *kwds);
PyObject* quant_int4_linear (PyObject *self, PyObject *args, PyObject *kwds);

#ifdef __cplusplus
}
#endif // __cplusplus

static PyMethodDef quant_methods[] = {
    {"quantize_int4", (PyCFunction)quant_quantize_int4, METH_VARARGS | METH_KEYWORDS, "A matrix as 4-bit codes and group scales (Q4_0 grid)"},
    {"dequantize_int4", (PyCFunction)quant_dequantize_int4, METH_VARARGS | METH_KEYWORDS, "The matrix 4-bit codes and group scales stand for"},
    {"int4_linear", (PyCFunction)quant_int4_linear, METH_VARARGS | METH_KEYWORDS, "x times a 4-bit matrix transposed, plus bias"},
    {NULL, NULL, 0, NULL}
};

static PyModuleDef Quant_Module = {
    .m_base = PyModuleDef_HEAD_INIT,
    .m_name = "quant",
    .m_doc  = "Custom Pytorch C++ Extension for quantized tensors",
    .m_size = -1,
    .m_methods = quant_methods,
};

PyMODINIT_FUNC PyInit_quant(void);

#endif // LIBM00NNY_QUANT_H
