/* demo-meta
{
  "id": "cutlass.layout.pitch_linear_tensor_coord",
  "learned": false,
  "title": "PitchLinear::TensorCoord · 读取逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "PitchLinear::TensorCoord": "取得该布局或张量视图使用的逻辑坐标类型。"
  },
  "knowledge_points": [
    "静态核对 PitchLinear 的 TensorCoord 与其公开的坐标类型一致。"
  ],
  "prerequisites": [
    "cutlass.layout.pitch_linear_layout",
    "cutlass.layout.pitch_linear_coord"
  ]
}
*/
#include <type_traits>
#include <cutlass/layout/pitch_linear.h>

int main() {
    using PitchLinear = cutlass::layout::PitchLinear;
    using Coordinate = PitchLinear::TensorCoord;
    static_assert(std::is_same_v<Coordinate, cutlass::layout::PitchLinearCoord>);
}
