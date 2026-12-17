/* demo-meta
{
  "id": "cute.tensor.make_tile",
  "learned": false,
  "title": "make_tile · 组合各轴分块描述",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_tile": "把各轴的分块描述组合在一起. 此处两个整数分别是块的行数和列数."
  },
  "knowledge_points": [
    "(2,4) 描述一个 2 行 4 列的块. 这里只构造描述, 不切分数据."
  ],
  "prerequisites": [
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto tile = make_tile(_2{}, _4{});
    static_assert(get<0>(tile) == 2 && get<1>(tile) == 4);
}
