/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_volta_accumulator_tile_iterator_fragment",
  "learned": false,
  "title": "MmaVoltaTensorOpAccumulatorTileIterator::Fragment · 取得 Volta warp 累加器的片段类型",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaVoltaTensorOpAccumulatorTileIterator::Fragment": "取得 Volta warp 累加器的片段类型。"
  },
  "knowledge_points": [
    "32×32 的 FP32 累加 tile 分给 32 个线程，每线程的完整片段是 32 个 FP32 元素。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_volta_accumulator_tile_iterator",
    "cutlass.gemm.gemm_shape",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/mma_tensor_op_tile_iterator_sm70.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    using MmaVoltaTensorOpAccumulatorTileIterator = cutlass::gemm::warp::MmaVoltaTensorOpAccumulatorTileIterator<
        cutlass::MatrixShape<32, 32>, float, Row, cutlass::gemm::GemmShape<16, 16, 4>,
        cutlass::MatrixShape<1, 1>>;
    static_assert(std::is_same_v<MmaVoltaTensorOpAccumulatorTileIterator::Fragment, cutlass::Array<float, 32>>);
}
