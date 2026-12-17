/* demo-meta
{
  "id": "cutlass.gemm.op_saturate",
  "learned": false,
  "title": "OpMultiplyAddSaturate · 为整数乘加选择饱和操作",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OpMultiplyAddSaturate": "作为编译期标签传给支持饱和运算的整数指令模板."
  },
  "knowledge_points": [
    "与普通乘加标签使用不同的类型. 这里只检查模板选择."
  ],
  "prerequisites": [
    "cutlass.gemm.op_multiply_add"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/mma.h>

using namespace cute;

int main() {
    static_assert(!std::is_same_v<cutlass::arch::OpMultiplyAddSaturate, cutlass::arch::OpMultiplyAdd>);
}
