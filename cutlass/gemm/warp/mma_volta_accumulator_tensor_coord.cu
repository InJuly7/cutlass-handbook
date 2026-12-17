/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_volta_accumulator_tensor_coord",
  "learned": false,
  "title": "MmaVoltaTensorOpAccumulatorTileIterator::TensorCoord · 读取 Volta 累加片段的矩阵坐标",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaVoltaTensorOpAccumulatorTileIterator::TensorCoord": "读取 Volta 累加片段的矩阵坐标"
  },
  "knowledge_points": [
    "用静态断言核对构造后的类型。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord",
    "cutlass.gemm.warp.mma_volta_accumulator_tile_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/mma_tensor_op_tile_iterator_sm70.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    using MmaVoltaTensorOpAccumulatorTileIterator =
        cutlass::gemm::warp::MmaVoltaTensorOpAccumulatorTileIterator<
            cutlass::MatrixShape<32, 32>, float, Row, cutlass::MatrixShape<16, 16>,
            cutlass::MatrixShape<1, 1>>;
    static_assert(std::is_same_v<MmaVoltaTensorOpAccumulatorTileIterator::TensorCoord, cutlass::MatrixCoord>);
}
