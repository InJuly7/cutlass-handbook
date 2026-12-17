/* demo-meta
{
  "id": "cutlass.gemm.op_multiply_add_fast_accum",
  "learned": false,
  "title": "OpMultiplyAddFastAccum · 为 FP8 GEMM 选择快速累加运算标签",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "primitives": {
    "OpMultiplyAddFastAccum": "将快速累加类型传给经典 GEMM 配置，具体运算由架构和模板特化决定。"
  },
  "lesson": "primitive",
  "knowledge_points": [
    "编译期切换模板布尔参数，分别得到普通乘加和快速累加标签。"
  ],
  "prerequisites": [
    "cutlass.gemm.op_multiply_add"
  ]
}
*/
#include <type_traits>
#include <cutlass/arch/mma.h>

template<bool FastAccum>
using Strategy = std::conditional_t<FastAccum,
    cutlass::arch::OpMultiplyAddFastAccum,
    cutlass::arch::OpMultiplyAdd>;

int main() {
    static_assert(std::is_same_v<Strategy<true>, cutlass::arch::OpMultiplyAddFastAccum>);
    static_assert(std::is_same_v<Strategy<false>, cutlass::arch::OpMultiplyAdd>);
}
