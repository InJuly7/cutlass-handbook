/* demo-meta
{
  "id": "cutlass.gemm.collective_mma_internal_layout_sfa",
  "learned": false,
  "title": "CollectiveMma::InternalLayoutSFA · 读取 A 的内核尺度布局类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "cuda_arch": "sm_100a",
  "primitives": {
    "CollectiveMma::InternalLayoutSFA": "读取 SM100 主循环用于 A 的尺度的布局对象类型"
  },
  "knowledge_points": [
    "指针数组分组 GEMM 接收 A 的尺度布局数组地址。内部类型去掉一层指针，表示单个 group 使用的布局。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_mma_sm1xx_block_scaled_config",
    "cutlass.gemm.block_scaled_arguments_layout_sfa",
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
using GroupedMma = cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
    Element, Row*, 32, Element, Column*, 32, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAuto,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmNvf4Sm100>::CollectiveOp;

int main() {
    using CollectiveMma = GroupedMma;
    using Public = decltype(GroupedMma::Arguments::layout_SFA);
    static_assert(std::is_same_v<CollectiveMma::InternalLayoutSFA, std::remove_pointer_t<Public>>);
}
