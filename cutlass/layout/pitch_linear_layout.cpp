/* demo-meta
{
  "id": "cutlass.layout.pitch_linear_layout",
  "learned": false,
  "title": "PitchLinear · 把连续坐标映射到带行间填充的地址",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "PitchLinear": "把连续坐标映射到带行间填充的地址"
  },
  "knowledge_points": [
    "对照 pitch=16 和紧密 pitch=10 的布局，验证同一坐标的偏移和反向映射。"
  ],
  "prerequisites": [
    "cutlass.layout.pitch_linear_coord"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/pitch_linear.h>

int main() {
    using Layout = cutlass::layout::PitchLinear;
    cutlass::PitchLinearCoord location(5, 2);
    Layout padded(16);
    Layout packed = Layout::packed({10, 3});
    assert(padded(location) == 37 && packed(location) == 25);
    auto restored = padded.inverse(37);
    assert(restored.contiguous() == 5 && restored.strided() == 2);
}
