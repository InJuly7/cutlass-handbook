/* demo-meta
{
  "id": "cutlass.gemm.collective_mma_element_sf",
  "learned": false,
  "title": "CollectiveMma::ElementSF · 读取主循环采用的尺度类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "CollectiveMma::ElementSF": "读取主循环采用的尺度类型"
  },
  "knowledge_points": [
    "检查由 NVFP4 实例化的主循环将 UE4M3 作为 A、B 共同采用的尺度元素。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm100_nvf4_1sm",
    "cutlass.numeric.float_ue4m3_t"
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
    using Scale = CollectiveMma::ElementSF;
    static_assert(std::is_same_v<Scale, cutlass::float_ue4m3_t>);
}
