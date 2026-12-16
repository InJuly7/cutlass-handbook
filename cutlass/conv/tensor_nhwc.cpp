/* demo-meta
{
  "id": "cutlass.conv.tensor_nhwc",
  "learned": false,
  "title": "TensorNHWC · 计算 NHWC 布局的元素偏移",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorNHWC": "按批次、高度、宽度和通道排列, 紧凑布局中通道轴连续."
  },
  "knowledge_points": [
    "对 2×4×5×3, 最后一个元素的偏移为 119. 相邻像素的起点相差 3."
  ],
  "prerequisites": [
    "cutlass.conv.tensor4d_coord"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/layout/tensor.h>

using namespace cute;

int main() {
    auto grid = cutlass::layout::TensorNHWC::packed({2,4,5,3});
    assert(grid({1,3,4,2}) == 119);
    assert(grid({0,0,1,0}) == 3);
}
