/* demo-meta
{
  "id": "cutlass.epilogue.warp.fragment_iterator_volta_tensor_op_fragment",
  "learned": false,
  "title": "FragmentIteratorVoltaTensorOp::Fragment · 取得 Volta 尾处理一次读取的类型",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FragmentIteratorVoltaTensorOp::Fragment": "取得 Volta 尾处理一次读取的类型。"
  },
  "knowledge_points": [
    "32×32 的 FP32 累加 tile 每 lane 保存 32 个元素，尾处理一次读取的片段有 16 个元素。"
  ],
  "prerequisites": [
    "cutlass.epilogue.warp.fragment_iterator_volta_tensor_op",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/epilogue/warp/fragment_iterator_volta_tensor_op.h>

int main() {
    using Tile = cutlass::gemm::GemmShape<32, 32, 4>;
    using Row = cutlass::layout::RowMajor;
    using FragmentIteratorVoltaTensorOp =
        cutlass::epilogue::warp::FragmentIteratorVoltaTensorOp<Tile, Tile, float, Row>;
    static_assert(std::is_same_v<FragmentIteratorVoltaTensorOp::Fragment, cutlass::Array<float, 16>>);
    static_assert(FragmentIteratorVoltaTensorOp::AccumulatorTile::kElements == 32);
}
