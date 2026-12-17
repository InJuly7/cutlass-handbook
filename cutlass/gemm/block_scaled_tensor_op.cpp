/* demo-meta
{
  "id": "cutlass.gemm.block_scaled_tensor_op",
  "learned": false,
  "title": "OpClassBlockScaledTensorOp · 选择带块尺度的 Tensor Core 操作类别",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "OpClassBlockScaledTensorOp": "选择带块尺度的 Tensor Core 操作类别"
  },
  "knowledge_points": [
    "用编译期分派识别块缩放标签。两个标签都没有运行期字段，块缩放标签单独进入需要输入尺度的分支。"
  ],
  "prerequisites": [
    "cutlass.gemm.tensor_op"
  ]
}
*/
#include <type_traits>
#include <cutlass/arch/mma.h>

template<class OperatorClass>
constexpr bool consumes_block_scales(OperatorClass) {
    return false;
}

constexpr bool consumes_block_scales(cutlass::arch::OpClassBlockScaledTensorOp) {
    return true;
}

int main() {
    using Scaled = cutlass::arch::OpClassBlockScaledTensorOp;
    static_assert(std::is_empty_v<Scaled>);
    static_assert(consumes_block_scales(Scaled{}));
    static_assert(!consumes_block_scales(cutlass::arch::OpClassTensorOp{}));
}
