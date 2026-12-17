/* demo-meta
{
  "id": "cutlass.conv.tensor_ndhwc",
  "learned": false,
  "title": "TensorNDHWC · 将五维坐标映射到线性地址",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorNDHWC": "通道连续布局，深度步长跨过一个高度、宽度与通道构成的平面。"
  },
  "knowledge_points": [
    "用 2×3×4×5×6 计算连续布局，核对深度和批次步长以及任意坐标的偏移。"
  ],
  "prerequisites": [
    "cutlass.conv.tensor5d_coord"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/tensor.h>

int main() {
    auto layout = cutlass::layout::TensorNDHWC::packed({2, 3, 4, 5, 6});
    assert(layout({0, 0, 0, 0, 1}) == 1);
    assert(layout({0, 1, 0, 0, 0}) == 120);
    assert(layout({1, 0, 0, 0, 0}) == 360);
    assert(layout({1, 2, 3, 4, 5}) == 719);
}
