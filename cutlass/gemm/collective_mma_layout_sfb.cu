/* demo-meta
{
  "id": "cutlass.gemm.collective_mma_layout_sfb",
  "learned": false,
  "title": "CollectiveMma::LayoutSFB · 读取 B 的尺度布局参数类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "cuda_arch": "sm_100a",
  "primitives": {
    "CollectiveMma::LayoutSFB": "读取 SM100 主循环用于 B 的尺度的公开布局参数类型"
  },
  "knowledge_points": [
    "普通 GEMM 的 B 的尺度布局参数是布局对象。指针数组分组 GEMM 的对应参数是布局指针。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_mma_sm1xx_block_scaled_config",
    "cutlass.gemm.block_scaled_arguments_layout_sfb",
    "cutlass.gemm.sm100_ptr_array_nvf4_1sm"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using Element = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Tile = cute::Shape<cute::Int<128>, cute::Int<256>, cute::Int<256>>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
using RegularMma = cutlass::gemm::collective::CollectiveBuilder<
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
    {
        using CollectiveMma = RegularMma;
        static_assert(!std::is_pointer_v<CollectiveMma::LayoutSFB>);
    }
    {
        using CollectiveMma = GroupedMma;
        static_assert(std::is_pointer_v<CollectiveMma::LayoutSFB>);
    }
}
