/* demo-meta
{
  "id": "cutlass.layout.tensorop_multiplicand_congruous",
  "learned": false,
  "title": "TensorOpMultiplicandCongruous · 为 Tensor Core 操作数构造共享内存布局",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorOpMultiplicandCongruous": "通过元素位宽和 Crosswise 参数选择适合 Tensor Core 加载的地址排列。"
  },
  "knowledge_points": [
    "核对一次 128 位访问包含 4 个元素，并检查 packed 保留连续维的长度 32 作为步长。"
  ],
  "prerequisites": [
    "cute.layout.stride"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/tensor_op_multiplicand_sm75.h>

int main() {
    using Layout = cutlass::layout::TensorOpMultiplicandCongruous<32, 32>;
    auto layout = Layout::packed({32, 8});
    static_assert(Layout::kAccessSize == 128 && Layout::kElementsPerAccess == 4);
    assert(layout.stride()[0] == 32);
    assert(layout({0, 0}) == 0);
    assert(layout({0, 1}) != layout({0, 0}));
}
