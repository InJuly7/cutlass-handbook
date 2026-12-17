/* demo-meta
{
  "id": "cutlass.conv.tensor_nhwc_tensor_coord",
  "learned": false,
  "title": "TensorNHWC::TensorCoord · 读取逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorNHWC::TensorCoord": "取得该布局或张量视图使用的逻辑坐标类型。"
  },
  "knowledge_points": [
    "核对布局提供 4 维张量坐标类型。"
  ],
  "prerequisites": [
    "cutlass.conv.tensor_nhwc",
    "cutlass.conv.tensor4d_coord"
  ]
}
*/
#include <type_traits>
#include <cutlass/layout/tensor.h>

int main() {
    using TensorNHWC = cutlass::layout::TensorNHWC;
    static_assert(std::is_same_v<TensorNHWC::TensorCoord, cutlass::Tensor4DCoord>);
}
