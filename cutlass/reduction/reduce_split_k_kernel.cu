/* demo-meta
{
  "id": "cutlass.reduction.reduce_split_k_kernel",
  "learned": false,
  "title": "cutlass::reduction::kernel::ReduceSplitK · 为 Split-K 部分结果构造归约 kernel",
  "standard": "c++17",
  "section": "cutlass/reduction",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reduction::kernel::ReduceSplitK": "为 Split-K 部分结果构造归约 kernel"
  },
  "knowledge_points": [
    "检查每次读取 4 个元素、每阶段读取 2 个分区，并保留指定的累加与尾处理操作。"
  ],
  "prerequisites": [
    "cutlass.gemm.linear_combination",
    "cutlass.layout.matrix_shape",
    "cutlass.reduction.reduce_add_fragments"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/reduction/kernel/reduce_split_k.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/reduction/thread/reduction_operators.h>

using Sum = cutlass::reduction::thread::ReduceAdd<float,float,4>;
using End = cutlass::epilogue::thread::LinearCombination<float,4,float,float>;
using Kernel = cutlass::reduction::kernel::ReduceSplitK<cutlass::MatrixShape<4,128>,End,Sum,2>;
int main() {
    static_assert(Kernel::kElementsPerAccess==4 && Kernel::kPartitionsPerStage==2);
    static_assert(std::is_same_v<typename Kernel::ReductionOp,Sum>);
    static_assert(std::is_same_v<typename Kernel::ElementAccumulator,float>);
}
