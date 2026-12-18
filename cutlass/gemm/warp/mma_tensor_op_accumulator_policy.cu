/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_accumulator_policy",
  "learned": false,
  "title": "MmaTensorOpAccumulatorTileIterator::Policy · 取得 TensorOp 累加 tile 的指令划分",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpAccumulatorTileIterator::Policy": "取得 TensorOp 累加 tile 的指令划分"
  },
  "knowledge_points": [
    "对 32×32 FP32 累加 tile 和 16×8×16 指令，验证 M、N 分别有 2 和 4 个指令 tile。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_tensor_op_accumulator_tile_iterator_fragment"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/gemm/warp/mma_tensor_op_tile_iterator.h>
int main() {
    using MmaTensorOpAccumulatorTileIterator = cutlass::gemm::warp::MmaTensorOpAccumulatorTileIterator<
        cutlass::MatrixShape<32,32>, float, cutlass::layout::RowMajor,
        cutlass::gemm::GemmShape<16,8,16>, cutlass::MatrixShape<1,1>>;
    using Plan = typename MmaTensorOpAccumulatorTileIterator::Policy;
    static_assert(Plan::kDivisible);
    static_assert(Plan::MmaIterations::kRow == 2 && Plan::MmaIterations::kColumn == 4);
}
