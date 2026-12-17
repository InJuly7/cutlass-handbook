/* demo-meta
{
  "id": "cutlass.gemm.sm100_ptr_array_dense_2sm",
  "learned": false,
  "title": "KernelPtrArrayTmaWarpSpecialized2SmSm100 · 为 2 SM 构造 SM100 主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "lesson": "primitive",
  "primitives": {
    "KernelPtrArrayTmaWarpSpecialized2SmSm100": "为 指针数组 GEMM 选择 DENSE 输入的 TMA warp 专用主循环."
  },
  "knowledge_points": [
    "传入 2 SM tile 与 cluster 形状, 编译时检查 CollectiveBuilder 生成的 MMA atom 覆盖 2 个 CTA."
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cute.layout.size",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.half_t",
    "cutlass.gemm.sm100"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using Elem = cutlass::half_t;
    using AOrder = cutlass::layout::RowMajor*;
    using BOrder = cutlass::layout::ColumnMajor*;
    using Tile = cute::Shape<cute::Int<256>, cute::_256, cute::Int<64>>;
    using Cluster = cute::Shape<cute::Int<2>, cute::_1, cute::_1>;
    using Schedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecialized2SmSm100;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
        Elem, AOrder, 8, Elem, BOrder, 8, float,
        Tile, Cluster, cutlass::gemm::collective::StageCountAuto, Schedule>::CollectiveOp;
    using Tiled = typename Mainloop::TiledMma;
    static_assert(cute::size(typename Tiled::AtomThrID{}) == 2);
}
