/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt_tile_iterator_tensor_coord",
  "learned": false,
  "title": "MmaSimtTileIterator::TensorCoord · 读取 SIMT 累加片段的矩阵坐标",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaSimtTileIterator::TensorCoord": "读取 SIMT 累加片段的矩阵坐标"
  },
  "knowledge_points": [
    "用静态断言核对构造后的类型。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord",
    "cutlass.gemm.warp.mma_simt_tile_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/mma_simt.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    using Policy = cutlass::gemm::warp::MmaSimtPolicy<
        cutlass::MatrixShape<4, 8>, cutlass::layout::RowMajorInterleaved<2>, cutlass::gemm::GemmShape<4, 4, 1>>;
    using MmaSimtTileIterator = cutlass::gemm::warp::MmaSimtTileIterator<
        cutlass::MatrixShape<16, 32>, cutlass::gemm::Operand::kC, float, Row, Policy>;
    static_assert(std::is_same_v<MmaSimtTileIterator::TensorCoord, cutlass::MatrixCoord>);
}
