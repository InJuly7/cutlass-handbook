/* demo-meta
{
  "id": "cutlass.conv.tensor_ndhwc_tensor_coord",
  "learned": false,
  "title": "TensorNDHWC::TensorCoord · 读取逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorNDHWC::TensorCoord": "取得该布局或张量视图使用的逻辑坐标类型。"
  },
  "knowledge_points": [
    "核对布局提供 5 维张量坐标类型。"
  ],
  "prerequisites": [
    "cutlass.conv.tensor_ndhwc",
    "cutlass.conv.tensor5d_coord"
  ]
}
*/
#include <type_traits>
#include <cutlass/layout/tensor.h>

int main() {
    using TensorNDHWC = cutlass::layout::TensorNDHWC;
    static_assert(std::is_same_v<TensorNDHWC::TensorCoord, cutlass::Tensor5DCoord>);
}
