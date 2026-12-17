/* demo-meta
{
  "id": "cutlass.gemm.collective_mma_sm1xx_block_scaled_config",
  "learned": false,
  "title": "CollectiveMma::Sm1xxBlkScaledConfig · 从 NVFP4 主循环取得尺度配置",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "CollectiveMma::Sm1xxBlkScaledConfig": "从 NVFP4 主循环取得尺度配置"
  },
  "knowledge_points": [
    "检查主循环公开的布局配置绑定到 NVFP4 的 16 元素缩放宽度。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm100_nvf4_1sm",
    "cutlass.gemm.sm1xx_block_scaled_config"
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

int main() {
    using Selected = CollectiveMma::Sm1xxBlkScaledConfig;
    using Expected = cutlass::detail::Sm1xxBlockScaledConfig<16>;
    static_assert(std::is_same_v<Selected, Expected>);
}
