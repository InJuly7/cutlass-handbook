/* demo-meta
{
  "id": "cutlass.gemm.sm100_fast_fp32_smem_2sm",
  "learned": false,
  "title": "KernelTmaWarpSpecialized2SmFastFP32SmemSm100 · 构造矩阵乘主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelTmaWarpSpecialized2SmFastFP32SmemSm100": "指定 A 从共享内存读入的双 SM FastFP32 主循环，使用 BF16 Tensor Core 模拟 FP32 乘加。"
  },
  "knowledge_points": [
    "构建浮点输入的 256×128×16 tile，核对单次 MMA 使用两 CTA。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cute.layout.size",
    "cutlass.gemm.sm100"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using A = float;
    using B = float;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<256>, cute::Int<128>, cute::Int<16>>;
    using Cluster = cute::Shape<cute::Int<2>, cute::_1, cute::_1>;
    using Policy = cutlass::gemm::KernelTmaWarpSpecialized2SmFastFP32SmemSm100;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
        A, Row, 4, B, Col, 4, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Policy>::CollectiveOp;
    using Mma = typename Mainloop::TiledMma;
    static_assert(cute::size(typename Mma::AtomThrID{}) == 2);
}
