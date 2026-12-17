/* demo-meta
{
  "id": "cutlass.gemm.collective_mma_mixed_input_element_scale",
  "learned": false,
  "title": "CollectiveMma::ElementScale · 读取被转换操作数使用的尺度元素类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "CollectiveMma::ElementScale": "读取被转换操作数使用的尺度元素类型"
  },
  "knowledge_points": [
    "INT4 权重与 BF16 输入搭配时，权重类型元组指定 BF16 尺度，主循环公开相同的 BF16 尺度元素类型。"
  ],
  "prerequisites": [
    "cutlass.numeric.int4",
    "cutlass.numeric.bf16",
    "cutlass.epilogue.tuple",
    "cutlass.gemm.kernel_cooperative",
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_count_fixed",
    "cutlass.gemm.sm90",
    "cutlass.gemm.tensor_op",
    "cute.layout.shape",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
using namespace cutlass::gemm;
using H = cutlass::bfloat16_t;
using Weight = cutlass::int4b_t;
using TileShape = Shape<_128,_128,_64>;
using Cluster = Shape<_1,_1,_1>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;

template <class Input>
using Main = typename collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    Input, Row, 32, H, Col, 8, float, TileShape, Cluster,
    collective::StageCount<3>, KernelTmaWarpSpecializedCooperative>::CollectiveOp;

int main() {
    using CollectiveMma = Main<cute::tuple<Weight,H>>;
    static_assert(std::is_same_v<CollectiveMma::ElementScale,H>);
}
