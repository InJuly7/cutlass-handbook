/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_volta_accumulator_instruction_shape",
  "learned": false,
  "title": "MmaVoltaTensorOpAccumulatorTileIterator::InstructionShape · 读取 warp 乘加或累加迭代器的指令形状",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaVoltaTensorOpAccumulatorTileIterator::InstructionShape": "读取 warp 乘加或累加迭代器的指令形状"
  },
  "knowledge_points": [
    "核对公开指令形状与构造的指令 tile 一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_volta_accumulator_policy"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/gemm/warp/mma_tensor_op_tile_iterator_sm70.h>
int main() {
    using MmaVoltaTensorOpAccumulatorTileIterator = cutlass::gemm::warp::MmaVoltaTensorOpAccumulatorTileIterator<
        cutlass::MatrixShape<64,32>, float, cutlass::layout::RowMajor,
        cutlass::gemm::GemmShape<16,16,4>, cutlass::MatrixShape<1,1>>;
    static_assert(std::is_same_v<typename MmaVoltaTensorOpAccumulatorTileIterator::InstructionShape,cutlass::gemm::GemmShape<16,16,4>>);
}
