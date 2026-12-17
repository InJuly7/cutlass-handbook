/* demo-meta
{
  "id": "cutlass.epilogue.warp.fragment_iterator_volta_tensor_op",
  "learned": false,
  "title": "FragmentIteratorVoltaTensorOp · 构造 Volta 尾处理的累加片段迭代器",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FragmentIteratorVoltaTensorOp": "构造 Volta 尾处理的累加片段迭代器。"
  },
  "knowledge_points": [
    "以一个 32×32×4 的交错 tile 构造行主序 FP32 迭代器，确认迭代器接收完整累加器并分两次读取。"
  ],
  "prerequisites": [
    "cutlass.epilogue.warp.fragment_iterator_tensor_op"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/epilogue/warp/fragment_iterator_volta_tensor_op.h>

int main() {
    using Tile = cutlass::gemm::GemmShape<32, 32, 4>;
    using Row = cutlass::layout::RowMajor;
    using Iterator = cutlass::epilogue::warp::FragmentIteratorVoltaTensorOp<Tile, Tile, float, Row>;
    static_assert(std::is_constructible_v<Iterator, Iterator::AccumulatorTile const&>);
    static_assert(Iterator::kIterations == 2);
    Iterator::AccumulatorTile accumulator{};
    [[maybe_unused]] Iterator iterator(accumulator);
}
