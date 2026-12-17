/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_fragment_iterator_fragment",
  "learned": false,
  "title": "MmaTensorOpFragmentIterator::Fragment · 双 GEMM 累加切片的输出片段",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpFragmentIterator::Fragment": "双 GEMM 累加切片的输出片段。"
  },
  "knowledge_points": [
    "用 16×8 切片核对每线程取得四个元素，原 16×16 累加 tile 每线程保存八个元素。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_tensor_op_fragment_iterator",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/warp/mma_tensor_op_fragment_iterator.h>
#include <cutlass/epilogue/thread/linear_combination.h>

int main() {
    using Cell = cutlass::MatrixShape<16, 8>;
    using Accum = cutlass::MatrixShape<16, 16>;
    using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
    using Epilogue = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;
    using MmaTensorOpFragmentIterator = cutlass::gemm::warp::MmaTensorOpFragmentIterator<
        Cell, Accum, 8, float, float, cutlass::layout::ColumnMajor, Instruction, Epilogue>;
    static_assert(std::is_same_v<MmaTensorOpFragmentIterator::Fragment, cutlass::Array<float, 4>>);
    static_assert(MmaTensorOpFragmentIterator::AccumulatorFragment::kElements == 8);
}
