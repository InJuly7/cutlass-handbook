/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt_tile_iterator_iterations",
  "learned": false,
  "title": "MmaSimtTileIterator::Iterations · 读出一个 lane 的累加块访问网格",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaSimtTileIterator::Iterations": "读出一个 lane 的累加块访问网格"
  },
  "knowledge_points": [
    "将 32×64 的矩阵块分到 4×8 个 lane，每个 lane 对应 8×8 的子块。以 4×4 为一次访问的子块，得到两个行位置与两个列位置。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_simt_tile_iterator"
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
    static_assert(Iterations::kRow == 2 && Iterations::kColumn == 2);
}
