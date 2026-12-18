/* demo-meta
{
  "id": "cutlass.epilogue.sm90_get_smem_store_op_for_accumulator",
  "learned": false,
  "title": "sm90_get_smem_store_op_for_accumulator - 根据输出主序和 tile 选择 STSM 写回类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "sm90_get_smem_store_op_for_accumulator": "根据输出主序和 tile 选择 STSM 写回类型"
  },
  "knowledge_points": [
    "16 位元素根据连续轴和 tile 列数选择普通或转置 STSM, 32 位元素选择自动向量化写回."
  ],
  "prerequisites": [
    "cute.gmma.stsm",
    "cute.gmma.stsm_x2",
    "cute.gmma.stsm_transpose_x4",
    "cute.gmma.stsm_transpose_x2",
    "cute.algorithm.auto_vector",
    "cute.layout.shape",
    "cute.layout.stride_type",
    "cutlass.numeric.half_t"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/detail/layout.hpp>
#include <cutlass/detail/collective.hpp>
#include <cutlass/epilogue/collective/builders/sm90_common.inl>
using namespace cute;
int main() {
    using cutlass::epilogue::collective::detail::sm90_get_smem_store_op_for_accumulator;
    using H = cutlass::half_t;
    using Row = Stride<_16, _1>;
    using Col = Stride<_1, _16>;
    using Tile = Shape<_16, _16>;
    using Small = Shape<_16, _8>;
    static_assert(std::is_same_v<decltype(sm90_get_smem_store_op_for_accumulator<Row, H, Tile>()), SM90_U32x4_STSM_N>);
    static_assert(std::is_same_v<decltype(sm90_get_smem_store_op_for_accumulator<Col, H, Tile>()), SM90_U16x8_STSM_T>);
    static_assert(std::is_same_v<decltype(sm90_get_smem_store_op_for_accumulator<Row, H, Small>()), SM90_U32x2_STSM_N>);
    static_assert(std::is_same_v<decltype(sm90_get_smem_store_op_for_accumulator<Row, float, Tile>()), AutoVectorizingCopyWithAssumedAlignment<>>);
}
