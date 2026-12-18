/* demo-meta
{
  "id": "cute.tensor.tile",
  "learned": false,
  "title": "cute::Tile · 显式写出分块类型",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::Tile": "将每个轴的分块描述保存为元组类型, 与 make_tile 的推导结果对应."
  },
  "knowledge_points": [
    "类型中的轴顺序为 16, 8, 16. 这里只描述分块, 没有划分张量."
  ],
  "prerequisites": [
    "cute.tensor.make_tile"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

int main() {
    using Block = cute::Tile<_16, _8, _16>;
    static_assert(std::is_same_v<Block, decltype(make_tile(_16{}, _8{}, _16{}))>);
    static_assert(get<1>(Block{}) == 8);
}
