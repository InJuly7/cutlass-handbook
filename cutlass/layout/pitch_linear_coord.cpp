/* demo-meta
{
  "id": "cutlass.layout.pitch_linear_coord",
  "learned": false,
  "title": "PitchLinearCoord · 用连续轴和跨步轴表示二维位置",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "PitchLinearCoord": "用连续轴和跨步轴表示二维位置"
  },
  "knowledge_points": [
    "构造 (5, 2) 的位置，核对两轴的读写不会互相影响。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/pitch_linear_coord.h>

int main() {
    cutlass::PitchLinearCoord location(5, 2);
    assert(location.contiguous() == 5);
    assert(location.strided() == 2);
    location.strided() += 3;
    assert(location.contiguous() == 5 && location.strided() == 5);
}
