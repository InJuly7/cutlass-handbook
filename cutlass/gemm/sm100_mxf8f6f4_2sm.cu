/* demo-meta
{
  "id": "cutlass.gemm.sm100_mxf8f6f4_2sm",
  "learned": false,
  "title": "KernelTmaWarpSpecialized2SmMxf8f6f4Sm100 · 构造 2 SM MX 主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelTmaWarpSpecialized2SmMxf8f6f4Sm100": "在单次 GEMM 中显式选择使用 MXF8F6F4 MMA 的 TMA 主循环."
  },
  "knowledge_points": [
    "用 MXFP8 实例化 CollectiveBuilder, 验证生成的 MMA atom 覆盖 2 个 CTA."
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cute.layout.size",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cute.arch.float_e4m3",
    "cutlass.gemm.mx_float8_t",
    "cutlass.gemm.sm100",
    "cutlass.gemm.block_scaled_tensor_op"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using E = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<256>, cute::_256, cute::_128>;
    using Cluster = cute::Shape<cute::Int<2>, cute::_1, cute::_1>;
    using Schedule = cutlass::gemm::KernelTmaWarpSpecialized2SmMxf8f6f4Sm100;
    using Builder = cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
        E, Row, 16, E, Col, 16, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Schedule>;
    using Mma = typename Builder::CollectiveOp::TiledMma;
    static_assert(cute::size(typename Mma::AtomThrID{}) == 2);
}
