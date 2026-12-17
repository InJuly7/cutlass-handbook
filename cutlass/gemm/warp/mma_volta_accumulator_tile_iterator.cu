/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_volta_accumulator_tile_iterator",
  "learned": false,
  "title": "MmaVoltaTensorOpAccumulatorTileIterator · 构造 Volta 累加片段迭代器",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaVoltaTensorOpAccumulatorTileIterator": "构造 Volta 累加片段迭代器"
  },
  "knowledge_points": [
    "用静态断言核对构造后的类型。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_shape",
    "cutlass.layout.row_major"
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
    static_assert(MmaVoltaTensorOpAccumulatorTileIterator::kThreads == 32);
    static_assert(MmaVoltaTensorOpAccumulatorTileIterator::Fragment::kElements == 32);
}
