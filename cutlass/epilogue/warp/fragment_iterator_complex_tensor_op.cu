/* demo-meta
{
  "id": "cutlass.epilogue.warp.fragment_iterator_complex_tensor_op",
  "learned": false,
  "title": "FragmentIteratorComplexTensorOp · 把独立累加的实部和虚部重新组成复数片段",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FragmentIteratorComplexTensorOp": "把独立累加的实部和虚部重新组成复数片段"
  },
  "knowledge_points": [
    "在两次读取中分别核对两个输出的实部和虚部，覆盖全部四个复数累加值。"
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
#include <cutlass/epilogue/warp/fragment_iterator_complex_tensor_op.h>

int main() {
    using Tile = cutlass::gemm::GemmShape<16, 8, 16>;
    using Iterator = cutlass::epilogue::warp::FragmentIteratorComplexTensorOp<
        Tile, Tile, float, cutlass::Array<float, 4>, cutlass::layout::RowMajor>;
    Iterator::AccumulatorTile input{1.f, 2.f, 3.f, 4.f, 11.f, 12.f, 13.f, 14.f};
    Iterator iterator(input);
    for (int part = 0; part < 2; ++part) {
        Iterator::Fragment fragment{};
        iterator.load(fragment);
        for (int i = 0; i < 2; ++i) {
            assert(fragment[i].real() == float(1 + 2 * part + i));
            assert(fragment[i].imag() == float(11 + 2 * part + i));
        }
        ++iterator;
    }
}
