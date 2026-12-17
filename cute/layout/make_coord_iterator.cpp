/* demo-meta
{
  "id": "cute.layout.make_coord_iterator",
  "learned": false,
  "title": "make_coord_iterator · 从指定坐标迭代 tile",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_coord_iterator": "从零坐标或给定起点在形状中前进。默认首轴变化最快。"
  },
  "knowledge_points": [
    "从 2 × 3 形状的 (1, 0) 开始，下一次迭代转到 (0, 1)，再前进一步到 (1, 1)。"
  ],
  "prerequisites": [
    "cute.layout.make_shape",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

int main() {
    const auto extent = cute::make_shape(2, 3);
    auto cursor = cute::make_coord_iterator(cute::make_shape(1, 0), extent);
    const auto initial = *cursor;
    assert(cute::get<0>(initial) == 1 && cute::get<1>(initial) == 0);
    ++cursor;
    const auto wrapped = *cursor;
    assert(cute::get<0>(wrapped) == 0 && cute::get<1>(wrapped) == 1);
    ++cursor;
    assert(cute::get<0>(*cursor) == 1 && cute::get<1>(*cursor) == 1);
}
