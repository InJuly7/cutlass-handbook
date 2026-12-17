/* demo-meta
{
  "id": "cutlass.gemm.sm100_mixed_tma_cpasync_block_scaled_1sm",
  "learned": false,
  "title": "KernelMixedTmaCpAsyncWarpSpecialized1SmBlockScaledSm100 · 为 1 SM 构造块缩放混合加载",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "lesson": "primitive",
  "primitives": {
    "KernelMixedTmaCpAsyncWarpSpecialized1SmBlockScaledSm100": "通过 TMA 加载 A 操作数，通过 cp.async 加载 B 操作数的 Blackwell 主循环调度."
  },
  "knowledge_points": [
    "核对 MMA atom 使用 1 个 CTA，且每 CTA 的 B 操作数异步加载工作交给 128 个线程."
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cute.layout.size",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.float_e2m1_t",
    "cutlass.numeric.nv_float4_t",
    "cutlass.gemm.sm100",
    "cutlass.gemm.block_scaled_tensor_op"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using Element = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<128>, cute::Int<64>, cute::Int<256>>;
    using Cluster = cute::Shape<cute::Int<1>, cute::_1, cute::_1>;
    using Schedule = cutlass::gemm::KernelMixedTmaCpAsyncWarpSpecialized1SmBlockScaledSm100;
    using Builder = cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
        Element, Row, 32, Element, Col, 32, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Schedule>;
    using Mma = typename Builder::CollectiveOp::TiledMma;
    static_assert(cute::size(typename Mma::AtomThrID{}) == 1);
    static_assert(Builder::NumLoadThreadsCpAsync == 128);
}
