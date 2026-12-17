/* demo-meta
{
  "id": "cute.tensor.select",
  "learned": false,
  "title": "select · 提取指定的轴",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "select": "从元组按下标抽取指定轴"
  },
  "knowledge_points": [
    "在 (4,6,8) 中选第 0 和第 2 轴得到 (4,8), 交换次序得到 (8,4)."
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto shape = make_shape(4, 6, 8);
    static_assert(select<0, 2>(shape) == make_shape(4, 8));
    static_assert(select<2, 0>(shape) == make_shape(8, 4));
}
