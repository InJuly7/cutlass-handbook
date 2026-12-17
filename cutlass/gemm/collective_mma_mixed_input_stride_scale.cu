/* demo-meta
{
  "id": "cutlass.gemm.collective_mma_mixed_input_stride_scale",
  "learned": false,
  "title": "CollectiveMma::StrideScale · 读取并配置混合输入尺度的步幅类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "CollectiveMma::StrideScale": "读取并配置混合输入尺度的步幅类型"
  },
  "knowledge_points": [
    "128 个外轴位置、两个 K 分组和两个批次以 1、128、256 为步幅，三个轴分别推进一个尺度、128 个尺度与 256 个尺度。"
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
    "cutlass.layout.column_major",
    "cute.layout.make_layout",
    "cute.layout.make_shape"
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
    auto shape = make_shape(128, 2, 2);
    CollectiveMma::StrideScale stride{cute::_1{}, 128, 256};
    auto layout = make_layout(shape, stride);
    assert(layout(1,0,0) == 1 && layout(0,1,0) == 128 && layout(0,0,1) == 256);
}
