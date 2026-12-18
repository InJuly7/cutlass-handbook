/* demo-meta
{
  "id": "cutlass.gemm.collective_mma_layout_sfa",
  "learned": false,
  "title": "CollectiveMma::LayoutSFA · 读取 A 的尺度布局参数类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "cuda_arch": "sm_90a",
  "primitives": {
    "CollectiveMma::LayoutSFA": "读取 SM90 主循环用于 A 的尺度的公开布局参数类型"
  },
  "knowledge_points": [
    "普通 GEMM 的 A 的尺度布局参数是布局对象。指针数组分组 GEMM 的对应参数是布局指针。"
  ],
  "prerequisites": [
    "cutlass.gemm.hopper_blockwise_cooperative",
    "cutlass.gemm.hopper_ptr_array_blockwise_cooperative",
    "cutlass.gemm.blockwise_deduce_layout_sfa",
    "cutlass.gemm.blockwise_deduce_layout_sfb",
    "cutlass.gemm.block_scaled_arguments_layout_sfa",
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cute.layout.size",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.float_e2m1_t",
    "cutlass.numeric.nv_float4_t",
    "cutlass.gemm.tensor_op",
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
namespace G = cutlass::gemm;
using Fp8 = cutlass::float_e4m3_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _128, _128>;
using Cluster = Shape<_1, _2, _1>;
using ScaleConfig = cutlass::detail::Sm90BlockwiseScaleConfig<1, 128, 128>;
using A = decltype(ScaleConfig::deduce_layoutSFA());
using B = decltype(ScaleConfig::deduce_layoutSFB());
using RegularMma = G::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    Fp8, cute::tuple<Row, A>, 16, Fp8, cute::tuple<Column, B>, 16,
    float, TileShape, Cluster, G::collective::StageCountAutoCarveout<0>,
    G::KernelTmaWarpSpecializedCooperativeFP8Blockwise>::CollectiveOp;
using GroupedMma = G::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    Fp8, cute::tuple<Row*, A*>, 16, Fp8, cute::tuple<Column*, B*>, 16,
    float, TileShape, Cluster, G::collective::StageCountAutoCarveout<0>,
    G::KernelPtrArrayTmaWarpSpecializedCooperativeFP8Blockwise>::CollectiveOp;

int main() {
    {
        using CollectiveMma = RegularMma;
        static_assert(std::is_same_v<CollectiveMma::LayoutSFA, A>);
    }
    {
        using CollectiveMma = GroupedMma;
        static_assert(std::is_same_v<CollectiveMma::LayoutSFA, A*>);
    }
}
