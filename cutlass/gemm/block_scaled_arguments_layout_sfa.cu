/* demo-meta
{
  "id": "cutlass.gemm.block_scaled_arguments_layout_sfa",
  "learned": false,
  "title": "Arguments::layout_SFA · 向主循环传递 A 的完整尺度布局",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Arguments::layout_SFA": "向主循环传递 A 的完整尺度布局"
  },
  "knowledge_points": [
    "Hopper FP8 主循环接收完整尺度布局，分组主循环接收各组布局的数组地址。核对两个不同问题大小。"
  ],
  "prerequisites": [
    "cutlass.gemm.hopper_blockwise_cooperative",
    "cutlass.gemm.hopper_ptr_array_blockwise_cooperative",
    "cutlass.gemm.blockwise_deduce_layout_sfa",
    "cutlass.gemm.blockwise_deduce_layout_sfb",
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cute.layout.size",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.float_e2m1_t",
    "cutlass.numeric.nv_float4_t",
    "cutlass.gemm.tensor_op",
    "cute.layout.make_shape",
    "cutlass.epilogue.tuple",
    "cute.arch.float_e4m3"
  ],
  "cuda_arch": "sm_90a"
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
    using Arguments = RegularMma::Arguments;
    using GroupedArguments = GroupedMma::Arguments;
    Arguments regular{};
    GroupedArguments grouped{};
    auto problem = make_shape(256, 256, 256, 1);
    regular.layout_SFA = ScaleConfig::tile_atom_to_shape_SFA(problem);
    auto second = ScaleConfig::tile_atom_to_shape_SFA(make_shape(128, 128, 128, 1));
    A layouts[]{regular.layout_SFA, second};
    grouped.layout_SFA = layouts;
    static_assert(std::is_same_v<decltype(Arguments::layout_SFA), A>);
    assert(grouped.layout_SFA[0](0, 0, 0) == 0);
    assert(grouped.layout_SFA[1](0, 0, 0) == 0);
    assert(size(grouped.layout_SFA[0]) > size(grouped.layout_SFA[1]));
}
