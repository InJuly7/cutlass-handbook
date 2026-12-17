/* demo-meta
{
  "id": "cutlass.gemm.sm100_block_scaled_1sm",
  "learned": false,
  "title": "KernelTmaWarpSpecialized1SmBlockScaledSm100 · 构造矩阵乘主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelTmaWarpSpecialized1SmBlockScaledSm100": "为单 SM 的分块缩放输入指定 TMA 主循环。"
  },
  "knowledge_points": [
    "用 NVFP4 元素选择对应缩放布局和 MMA 类型，核对 atom 配合一个 CTA。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.float_e2m1_t",
    "cute.layout.size",
    "cutlass.numeric.nv_float4_t",
    "cutlass.gemm.sm100",
    "cutlass.gemm.block_scaled_tensor_op"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using A = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using B = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<128>, cute::Int<64>, cute::Int<64>>;
    using Cluster = cute::Shape<cute::Int<1>, cute::_1, cute::_1>;
    using Policy = cutlass::gemm::KernelTmaWarpSpecialized1SmBlockScaledSm100;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
        A, Row, 32, B, Col, 32, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Policy>::CollectiveOp;
    using Mma = typename Mainloop::TiledMma;
    static_assert(cute::size(typename Mma::AtomThrID{}) == 1);
}
