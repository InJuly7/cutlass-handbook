/* demo-meta
{
  "id": "cute.tensor.make_coord",
  "learned": false,
  "title": "make_coord / _ · 固定一轴并保留另一轴",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "primitives": {
    "make_coord": "把各轴索引组合成一个坐标",
    "_": "作为切片占位符时保留该轴, 其余轴按给定索引固定"
  },
  "knowledge_points": [
    "a(1,_) 是第 2 行的视图. 修改 row(2) 会改变原张量的 a(1,2)."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto a = make_tensor<int>(make_shape(_3{}, _4{}));
    auto pos = make_coord(1, 2);
    a(pos) = 8;
    auto row = a(1, _);
    static_assert(size(row) == 4);
    assert(row(2) == 8);
    row(2) = 9;
    assert(a(1, 2) == 9);
}
