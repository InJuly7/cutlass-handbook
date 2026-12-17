/* demo-meta
{
  "id": "cutlass.gemm.device_gemm_blockwise",
  "learned": false,
  "title": "GemmBlockwise · 构造 Ada FP8 块缩放 GEMM",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_89",
  "lesson": "primitive",
  "primitives": {
    "GemmBlockwise": "在设备级 GEMM 类型中同时配置矩阵和块尺度参数"
  },
  "knowledge_points": [
    "实例化 SM89 FP8 输入和 BF16 输出的 128 元素块缩放配置，构造公开的参数对象。"
  ],
  "prerequisites": [
    "cutlass.arch.sm89_arch_tag",
    "cutlass.gemm.gemm_shape",
    "cute.arch.float_e4m3",
    "cutlass.numeric.bf16",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.gemm_arguments"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/gemm/device/gemm_blockwise.h>

using Fp8 = cutlass::float_e4m3_t;
using Bf16 = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Gemm = cutlass::gemm::device::GemmBlockwise<
    Fp8, Row, Fp8, Column, Bf16, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm89,
    cutlass::gemm::GemmShape<64, 128, 128>, cutlass::gemm::GemmShape<64, 64, 128>,
    cutlass::gemm::GemmShape<16, 8, 32>, float, Row, 128>;

int main() {
    using Arguments = Gemm::Arguments;
    static_assert(std::is_default_constructible_v<Arguments>);
}
