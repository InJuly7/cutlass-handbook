/* demo-meta
{
  "id": "cutlass.gemm.block_scaled_arguments_ptr_sfb",
  "learned": false,
  "title": "Arguments::ptr_SFB · 绑定 B 的尺度存储地址",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Arguments::ptr_SFB": "绑定 B 的尺度存储地址"
  },
  "knowledge_points": [
    "普通主循环绑定 B 的一个尺度数组，分组主循环绑定两个独立数组的地址表。检查地址层级和两个尺度值。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm100_nvf4_1sm",
    "cutlass.gemm.collective_mma_element_sf",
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
    using Scale = CollectiveMma::ElementSF;
    using Arguments = CollectiveMma::Arguments;
    using GroupedArguments = GroupedMma::Arguments;
    const Scale scales[]{Scale(2.f), Scale(4.f)};
    const Scale* groups[]{&scales[0], &scales[1]};
    Arguments regular{};
    GroupedArguments batched{};
    regular.ptr_SFB = scales;
    batched.ptr_SFB = groups;
    static_assert(std::is_same_v<decltype(Arguments::ptr_SFB), const Scale*>);
    static_assert(std::is_same_v<decltype(GroupedArguments::ptr_SFB), const Scale**>);
    assert(float(regular.ptr_SFB[1]) == 4.f);
    assert(float(batched.ptr_SFB[0][0]) == 2.f);
    assert(float(batched.ptr_SFB[1][0]) == 4.f);
}
