/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_accumulator_tile_iterator_fragment",
  "learned": false,
  "title": "MmaTensorOpAccumulatorTileIterator::Fragment · 取得 TensorOp 累加迭代器的片段类型",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpAccumulatorTileIterator::Fragment": "取得 TensorOp 累加迭代器的片段类型。"
  },
  "knowledge_points": [
    "核对 16×8 与 16×16 累加 tile 的片段容量。N 轴加宽一倍时，每 lane 从 4 个 FP32 累加元素增加到 8 个。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_tensor_op_accumulator_tile_iterator",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/mma_tensor_op_tile_iterator.h>

template<int Columns, int Elements>
constexpr void check_fragment() {
    using Row = cutlass::layout::RowMajor;
    using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
    using MmaTensorOpAccumulatorTileIterator = cutlass::gemm::warp::MmaTensorOpAccumulatorTileIterator<
        cutlass::MatrixShape<16, Columns>, float, Row, Instruction, cutlass::MatrixShape<1, 1>>;
    using Fragment = typename MmaTensorOpAccumulatorTileIterator::Fragment;
    static_assert(std::is_same_v<Fragment, cutlass::Array<float, Elements>>);
}

int main() {
    check_fragment<8, 4>();
    check_fragment<16, 8>();
}
