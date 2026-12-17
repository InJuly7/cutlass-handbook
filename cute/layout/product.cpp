/* demo-meta
{
  "id": "cute.layout.product",
  "learned": false,
  "title": "cute::product · 计算嵌套形状的总元素数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::product": "递归相乘整数元组的叶子。静态输入保持编译期结果。"
  },
  "knowledge_points": [
    "用嵌套 tile 核对元素总数能否被参与线程数整除，再用动态轴验证结果。"
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

int main() {
    constexpr auto tile = cute::make_shape(cute::make_shape(cute::_4{}, cute::_8{}), cute::_2{});
    static_assert(cute::product(tile) == 64);
    static_assert(cute::product(tile) % 32 == 0);

    int rows = 3;
    auto dynamic_tile = cute::make_shape(rows, cute::make_shape(cute::_4{}, cute::_2{}));
    assert(cute::product(dynamic_tile) == 24);
}
