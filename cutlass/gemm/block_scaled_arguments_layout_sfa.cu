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
    "将两个批次的 A 尺度坐标绑定到主循环参数，核对每组 16 个输入共享尺度，跨批次移动 3072 个尺度。",
    "分组主循环接收 A 的布局数组。对照两个形状不同的组，检查独立的尺度批次步距。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_mma_sm1xx_block_scaled_config",
    "cutlass.gemm.sm1xx_block_scaled_tile_sfa",
    "cutlass.gemm.sm100_ptr_array_nvf4_1sm"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using Element = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Tile = cute::Shape<cute::Int<128>, cute::Int<256>, cute::Int<256>>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
using CollectiveMma = cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
    Element, Row, 32, Element, Column, 32, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAuto,
    cutlass::gemm::KernelTmaWarpSpecialized1SmNvf4Sm100>::CollectiveOp;

using GroupedMma = cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
    Element, Row*, 32, Element, Column*, 32, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAuto,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmNvf4Sm100>::CollectiveOp;

int main() {
    using Arguments = CollectiveMma::Arguments;
    using Sm1xxBlockScaledConfig = CollectiveMma::Sm1xxBlkScaledConfig;
    auto problem = cute::make_shape(129, 257, 144, 2);
    Arguments arguments{};
    static_assert(std::is_same_v<decltype(Arguments::layout_SFA),
        decltype(Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA(problem))>);
    arguments.layout_SFA = Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA(problem);
    assert(arguments.layout_SFA(0, 15, 0) == 0);
    assert(arguments.layout_SFA(0, 16, 0) == 1);
    assert(arguments.layout_SFA(0, 0, 1) == 3072);
    using GroupedArguments = GroupedMma::Arguments;
    using Layout = decltype(Arguments::layout_SFA);
    const auto second = cute::make_shape(128, 128, 64, 2);
    Layout layouts[]{arguments.layout_SFA,
        Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA(second)};
    GroupedArguments grouped{};
    grouped.layout_SFA = layouts;
    static_assert(std::is_pointer_v<decltype(GroupedArguments::layout_SFA)>);
    assert(grouped.layout_SFA[0](0, 0, 1) == 3072);
    assert(grouped.layout_SFA[1](0, 0, 1) == 512);
}
