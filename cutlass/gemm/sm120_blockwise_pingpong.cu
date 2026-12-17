/* demo-meta
{
  "id": "cutlass.gemm.sm120_blockwise_pingpong",
  "learned": false,
  "title": "KernelTmaWarpSpecializedBlockwisePingpongSm120 · 构造矩阵乘主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelTmaWarpSpecializedBlockwisePingpongSm120": "给 FP8 GEMM 配置独立的分块缩放布局。使用 SM120 Ping-Pong 调度。"
  },
  "knowledge_points": [
    "检查构建的主循环保留传入的 A、B 缩放布局。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.gemm.sm120_blockwise_scale_config",
    "cute.arch.float_e4m3",
    "cutlass.epilogue.tuple",
    "cutlass.gemm.sm120"
  ],
  "cuda_arch": "sm_120a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using A = cutlass::float_e4m3_t;
    using B = cutlass::float_e4m3_t;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<64>, cute::Int<128>, cute::Int<128>>;
    using Cluster = cute::Shape<cute::Int<1>, cute::_1, cute::_1>;
    using Scale = cutlass::detail::Sm120BlockwiseScaleConfig<1, 128, 128>;
    using ScaleA = decltype(Scale::deduce_layoutSFA());
    using ScaleB = decltype(Scale::deduce_layoutSFB());
    using Policy = cutlass::gemm::KernelTmaWarpSpecializedBlockwisePingpongSm120;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp,
        A, cute::tuple<Row, ScaleA>, 16, B, cute::tuple<Col, ScaleB>, 16, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Policy>::CollectiveOp;
    static_assert(std::is_same_v<typename Mainloop::LayoutSFA, ScaleA>);
    static_assert(std::is_same_v<typename Mainloop::LayoutSFB, ScaleB>);
}
