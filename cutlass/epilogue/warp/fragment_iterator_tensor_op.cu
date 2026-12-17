/* demo-meta
{
  "id": "cutlass.epilogue.warp.fragment_iterator_tensor_op",
  "learned": false,
  "title": "FragmentIteratorTensorOp · 把 TensorOp 累加器切成逐次写回的行片段",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FragmentIteratorTensorOp": "把 TensorOp 累加器切成逐次写回的行片段"
  },
  "knowledge_points": [
    "用一条 16×8×16 指令的四个累加元素检查两次读取分别取前两个和后两个值。"
  ],
  "prerequisites": [
    "cutlass.numeric.array",
    "cutlass.gemm.gemm_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/array.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/epilogue/warp/fragment_iterator_tensor_op.h>

int main() {
    using Tile = cutlass::gemm::GemmShape<16, 8, 16>;
    using Row = cutlass::layout::RowMajor;
    using Iterator = cutlass::epilogue::warp::FragmentIteratorTensorOp<Tile, Tile, float, cutlass::Array<float, 4>, Row>;
    Iterator::AccumulatorTile input{5.f, 6.f, 7.f, 8.f};
    Iterator iterator(input);
    Iterator::Fragment fragment{};
    iterator.load(fragment);
    assert(fragment[0] == 5.f && fragment[1] == 6.f);
    ++iterator;
    iterator.load(fragment);
    assert(fragment[0] == 7.f && fragment[1] == 8.f);
}
