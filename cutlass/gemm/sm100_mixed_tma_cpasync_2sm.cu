/* demo-meta
{
  "id": "cutlass.gemm.sm100_mixed_tma_cpasync_2sm",
  "learned": false,
  "title": "KernelMixedTmaCpAsyncWarpSpecialized2SmSm100 · 为 2 SM 构造稠密混合加载",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "lesson": "primitive",
  "primitives": {
    "KernelMixedTmaCpAsyncWarpSpecialized2SmSm100": "通过 TMA 加载 A 操作数，通过 cp.async 加载 B 操作数的 Blackwell 主循环调度."
  },
  "knowledge_points": [
    "核对 MMA atom 使用 2 个 CTA，且每 CTA 的 B 操作数异步加载工作交给 64 个线程."
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cute.layout.size",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cute.arch.float_e4m3",
    "cutlass.gemm.sm100"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using Element = cutlass::float_e4m3_t;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<256>, cute::Int<16>, cute::Int<128>>;
    using Cluster = cute::Shape<cute::Int<2>, cute::_1, cute::_1>;
    using Schedule = cutlass::gemm::KernelMixedTmaCpAsyncWarpSpecialized2SmSm100;
    using Builder = cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
        Element, Row, 16, Element, Col, 16, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Schedule>;
    using Mma = typename Builder::CollectiveOp::TiledMma;
    static_assert(cute::size(typename Mma::AtomThrID{}) == 2);
    static_assert(Builder::NumLoadThreadsCpAsync == 64);
}
