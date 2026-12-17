/* demo-meta
{
  "id": "cutlass.gemm.has_auxiliary_load",
  "learned": false,
  "title": "HasAuxiliaryLoad_v · 检测主循环策略是否需要辅助加载",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "HasAuxiliaryLoad_v": "读取分派策略的编译期特征，用于决定是否分配辅助加载角色"
  },
  "knowledge_points": [
    "Hopper 指针数组 FP8 块缩放策略要求辅助加载。没有匹配特化的策略返回 false。"
  ],
  "prerequisites": [
    "cute.arch.float_e4m3",
    "cutlass.gemm.sm90_blockwise_scale_config",
    "cutlass.gemm.blockwise_deduce_layout_sfa",
    "cutlass.gemm.blockwise_deduce_layout_sfb",
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_count",
    "cutlass.gemm.tensor_op",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cute.layout.shape",
    "cutlass.epilogue.tuple",
    "cutlass.gemm.hopper_ptr_array_blockwise_cooperative"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
using Fp8 = cutlass::float_e4m3_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _128, _128>;
using Cluster = Shape<_1, _2, _1>;
using Scale = cutlass::detail::Sm90BlockwiseScaleConfig<1, 128, 128>;
using A = decltype(Scale::deduce_layoutSFA());
using B = decltype(Scale::deduce_layoutSFB());
using Schedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperativeFP8Blockwise;
using Collective = cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    Fp8, cute::tuple<Row*, A*>, 16, Fp8, cute::tuple<Column*, B*>, 16,
    float, TileShape, Cluster, cutlass::gemm::collective::StageCountAutoCarveout<0>, Schedule>::CollectiveOp;

int main() {
    using cutlass::gemm::kernel::detail::HasAuxiliaryLoad_v;
    struct UntaggedPolicy {};
    static_assert(!HasAuxiliaryLoad_v<UntaggedPolicy>);
    static_assert(HasAuxiliaryLoad_v<typename Collective::DispatchPolicy>);
}
