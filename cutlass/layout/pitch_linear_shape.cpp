/* demo-meta
{
  "id": "cutlass.layout.pitch_linear_shape",
  "learned": false,
  "title": "PitchLinearShape · 在类型中固定连续宽度和跨步高度",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "PitchLinearShape": "在类型中固定连续宽度和跨步高度"
  },
  "knowledge_points": [
    "构造 32×3 的静态矩形，核对两个轴的大小和 96 个逻辑位置。"
  ],
  "prerequisites": []
}
*/
#include <cutlass/layout/pitch_linear.h>

int main() {
    using Tile = cutlass::layout::PitchLinearShape<32, 3>;
    static_assert(Tile::kContiguous == 32);
    static_assert(Tile::kStrided == 3);
    static_assert(Tile::kCount == 96);
}
