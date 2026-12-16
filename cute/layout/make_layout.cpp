/* demo-meta
{
  "id": "cute.layout.make_layout",
  "learned": false,
  "title": "make_layout · 坐标如何变成偏移",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "primitives": {
    "make_layout": "把形状和步长组合成可调用的坐标到偏移映射, 本身不持有数据"
  },
  "knowledge_points": [
    "对这个二维布局, layout(i,j) = i × 5 + j × 1. (2,3) 对应偏移 13, 无需分配数组即可计算."
  ],
  "prerequisites": [
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto shape = make_shape(_3{}, _4{});
    constexpr auto step = make_stride(_5{}, _1{});
    constexpr auto layout = make_layout(shape, step);
    static_assert(layout(0, 0) == 0);
    static_assert(layout(1, 0) == 5);
    static_assert(layout(0, 1) == 1);
    static_assert(layout(2, 3) == 2 * 5 + 3 * 1);
}
