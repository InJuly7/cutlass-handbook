/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_volta_accumulator_policy",
  "learned": false,
  "title": "MmaVoltaTensorOpAccumulatorTileIterator::Policy · 取得 Volta 累加 tile 的交错分块",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaVoltaTensorOpAccumulatorTileIterator::Policy": "取得 Volta 累加 tile 的交错分块"
  },
  "knowledge_points": [
    "对 64×32 FP32 累加 tile，核对两个 32×32 的交错 tile 及每个交错 tile 中 2×2 个 16×16 指令位置。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_volta_accumulator_tile_iterator_fragment"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/gemm/warp/mma_tensor_op_tile_iterator_sm70.h>
int main() {
    using MmaVoltaTensorOpAccumulatorTileIterator = cutlass::gemm::warp::MmaVoltaTensorOpAccumulatorTileIterator<
        cutlass::MatrixShape<64,32>, float, cutlass::layout::RowMajor,
        cutlass::gemm::GemmShape<16,16,4>, cutlass::MatrixShape<1,1>>;
    using Plan = typename MmaVoltaTensorOpAccumulatorTileIterator::Policy;
    static_assert(Plan::InterleavedTile::kRow == 32 && Plan::InterleavedTile::kColumn == 32);
    static_assert(Plan::TileIterations::kRow == 2 && Plan::TileIterations::kColumn == 1);
    static_assert(Plan::MmaIterations::kRow == 2 && Plan::MmaIterations::kColumn == 2);
}
