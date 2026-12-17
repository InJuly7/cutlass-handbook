/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt_tile_iterator_delta",
  "learned": false,
  "title": "MmaSimtTileIterator::Delta · 读取 SIMT 累加块之间的坐标步距",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaSimtTileIterator::Delta": "读取 SIMT 累加块之间的坐标步距"
  },
  "knowledge_points": [
    "4×8 个 lane 各处理 4×4 子块。核对同一 lane 的下一组子块分别跨 16 行或 32 列。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_simt_tile_iterator_iterations"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/gemm/warp/mma_simt.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    using Policy = cutlass::gemm::warp::MmaSimtPolicy<
        cutlass::MatrixShape<4, 8>, cutlass::layout::RowMajorInterleaved<2>, cutlass::gemm::GemmShape<4, 4, 1>>;
    using MmaSimtTileIterator = cutlass::gemm::warp::MmaSimtTileIterator<
        cutlass::MatrixShape<32, 64>, cutlass::gemm::Operand::kC, float, Row, Policy>;
    using Iterations = MmaSimtTileIterator::Iterations;
    using Delta = MmaSimtTileIterator::Delta;
    static_assert(Delta::kRow == 16 && Delta::kColumn == 32);
    static_assert(Iterations::kRow * Delta::kRow == 32);
    static_assert(Iterations::kColumn * Delta::kColumn == 64);
}
