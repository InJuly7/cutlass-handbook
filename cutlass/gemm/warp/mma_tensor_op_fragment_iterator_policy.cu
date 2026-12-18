/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_fragment_iterator_policy",
  "learned": false,
  "title": "MmaTensorOpFragmentIterator::Policy · 读取前一个 GEMM 累加片段的分段次数",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpFragmentIterator::Policy": "读取前一个 GEMM 累加片段的分段次数"
  },
  "knowledge_points": [
    "把 16×32 累加 tile 划成四个 16×8 片段，对照 16×16 累加 tile 只有两段。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_tensor_op_fragment_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/warp/mma_tensor_op_fragment_iterator.h>
#include <cutlass/epilogue/thread/linear_combination.h>
template<int Columns>
constexpr void check() {
    using Cell = cutlass::MatrixShape<16,8>;
    using Accum = cutlass::MatrixShape<16,Columns>;
    using Instruction = cutlass::gemm::GemmShape<16,8,16>;
    using Op = cutlass::epilogue::thread::LinearCombination<float,4,float,float>;
    using MmaTensorOpFragmentIterator = cutlass::gemm::warp::MmaTensorOpFragmentIterator<
        Cell, Accum, 8, float, float, cutlass::layout::ColumnMajor, Instruction, Op>;
    static_assert(MmaTensorOpFragmentIterator::Policy::kIterations == Columns/8);
}
int main() {
    check<16>();
    check<32>();
}
