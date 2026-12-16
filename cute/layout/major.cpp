/* demo-meta
{
  "id": "cute.layout.major",
  "learned": false,
  "title": "GenRowMajor / GenColMajor / stride · 行主序与列主序",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "primitives": {
    "GenRowMajor": "为形状生成末轴连续的紧凑步长",
    "GenColMajor": "为形状生成首轴连续的紧凑步长",
    "stride": "读取指定轴的步长"
  },
  "knowledge_points": [
    "对 3×4 的平坦形状, 省略步长时默认首轴连续. 相同坐标 (1,2) 在两种顺序下分别落在 6 和 7."
  ],
  "prerequisites": [
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto shape = make_shape(_3{}, _4{});
    constexpr auto row = make_layout(shape, GenRowMajor{});
    constexpr auto col = make_layout(shape, GenColMajor{});
    static_assert(stride<0>(row) == 4 && stride<1>(row) == 1);
    static_assert(stride<0>(col) == 1 && stride<1>(col) == 3);
    static_assert(row(1, 2) == 6 && col(1, 2) == 7);
    static_assert(make_layout(shape)(1, 2) == col(1, 2));
}
