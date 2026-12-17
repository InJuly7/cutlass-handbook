/* demo-meta
{
  "id": "cutlass.gemm.sm100_cpasync_1sm",
  "learned": false,
  "title": "KernelWarpSpecialized1SmSm100 · 构造矩阵乘主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelWarpSpecialized1SmSm100": "为单 SM 的稠密主循环选择 cp.async 加载。"
  },
  "knowledge_points": [
    "构建窄 N 的 FP8 tile，检查 MMA atom 的 CTA 数以及 A 操作数复制计划的参与线程。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cute.arch.float_e4m3",
    "cute.layout.size",
    "cute.atom.tiled_copy_type",
    "cutlass.gemm.sm100"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using A = cutlass::float_e4m3_t;
    using B = cutlass::float_e4m3_t;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<128>, cute::Int<16>, cute::Int<128>>;
    using Cluster = cute::Shape<cute::Int<1>, cute::_1, cute::_1>;
    using Policy = cutlass::gemm::KernelWarpSpecialized1SmSm100;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
        A, Row, 16, B, Col, 16, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Policy>::CollectiveOp;
    using Mma = typename Mainloop::TiledMma;
    static_assert(cute::size(typename Mma::AtomThrID{}) == 1);
    static_assert(Mainloop::GmemTiledCopyA::TiledNumThr::value >= 32);
}
