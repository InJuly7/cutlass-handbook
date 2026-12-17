/* demo-meta
{
  "id": "cutlass.gemm.device_gemm_blockwise_layout_scale",
  "learned": false,
  "title": "GemmBlockwise::LayoutScale · 读取 Ada GEMM 的尺度布局",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_89",
  "lesson": "primitive",
  "primitives": {
    "GemmBlockwise::LayoutScale": "取得设备级块缩放 GEMM 公开的尺度布局类型"
  },
  "knowledge_points": [
    "此例的尺度数据按行存储。布局宽度为 2 时，第二行的第一个尺度位于偏移 2。"
  ],
  "prerequisites": [
    "cutlass.arch.sm89_arch_tag",
    "cutlass.gemm.gemm_shape",
    "cute.arch.float_e4m3",
    "cutlass.numeric.bf16",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.gemm.device_gemm_blockwise",
    "cutlass.gemm.tensor_op"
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
    using GemmBlockwise = Gemm;
    static_assert(std::is_same_v<GemmBlockwise::LayoutScale, Row>);
    auto layout = GemmBlockwise::LayoutScale::packed({3, 2});
    assert(layout({0, 1}) == 1 && layout({1, 0}) == 2);
}
