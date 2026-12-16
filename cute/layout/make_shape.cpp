/* demo-meta
{
  "id": "cute.layout.make_shape",
  "learned": false,
  "title": "make_shape / rank / get · 每个轴有多长",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "primitives": {
    "make_shape": "把各轴长度按给定次序组成形状, 不分配元素",
    "rank": "返回最外层轴的数量",
    "get": "按从 0 开始的模板下标取出一项"
  },
  "knowledge_points": [
    "约定第一轴为行, 第二轴为列. (3,4) 有 3 行 4 列, 合法坐标从 (0,0) 到 (2,3)."
  ],
  "prerequisites": [
    "cute.layout.int"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto shape = make_shape(_3{}, _4{});
    static_assert(rank(shape) == 2);
    static_assert(get<0>(shape) == 3);
    static_assert(get<1>(shape) == 4);
}
