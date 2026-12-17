/* demo-meta
{
  "id": "cutlass.gemm.tensor_op",
  "learned": false,
  "title": "OpClassTensorOp · 选择张量核心操作类别",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OpClassTensorOp": "指定使用 Tensor Core 操作类别, 具体指令由其他模板参数决定."
  },
  "knowledge_points": [
    "这是不持有数值的类型标签."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/arch/mma.h>

int main() {
    static_assert(std::is_empty_v<cutlass::arch::OpClassTensorOp>);
}
