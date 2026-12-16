/* demo-meta
{
  "id": "cute.tensor.underscore",
  "learned": false,
  "title": "_ · 切片时保留一轴",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "_": "作为切片占位符时保留该轴, 其余轴按给定索引固定"
  },
  "knowledge_points": [
    "固定第 1 行后还剩 4 个元素, 修改切片会写回原张量."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto a = make_tensor<int>(make_shape(_3{}, _4{}));
    a(1, 2) = 8;
    auto row = a(1, _);
    static_assert(size(row) == 4);
    assert(row(2) == 8);
    row(2) = 9;
    assert(a(1, 2) == 9);
}
