/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_fragment_iterator",
  "learned": false,
  "title": "MmaTensorOpFragmentIterator · 将第一个 GEMM 的累加片段分段变换为后续计算输入",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpFragmentIterator": "将第一个 GEMM 的累加片段分段变换为后续计算输入"
  },
  "knowledge_points": [
    "把 16×16 warp 累加器分成两个 16×8 片段，核对每段的值乘 alpha 后按顺序读出。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.layout.matrix_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/warp/mma_tensor_op_fragment_iterator.h>
#include <cutlass/epilogue/thread/linear_combination.h>

int main() {
    using Cell = cutlass::MatrixShape<16, 8>;
    using Accum = cutlass::MatrixShape<16, 16>;
    using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
    using Op = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;
    using Iterator = cutlass::gemm::warp::MmaTensorOpFragmentIterator<
        Cell, Accum, 8, float, float, cutlass::layout::ColumnMajor, Instruction, Op>;
    Iterator::AccumulatorFragment values{};
    for (int i = 0; i < 8; ++i) values[i] = float(i + 1);
    Iterator slices(values);
    Op scale(Op::Params{2.f, 0.f});
    for (int part = 0; part < 2; ++part) {
        Iterator::Fragment fragment{};
        slices.load(fragment, scale);
        for (int i = 0; i < 4; ++i) assert(fragment[i] == float(2 * (1 + 4 * part + i)));
        ++slices;
    }
}
