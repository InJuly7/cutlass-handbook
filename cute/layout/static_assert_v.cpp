/* demo-meta
{
  "id": "cute.layout.static_assert_v",
  "learned": false,
  "title": "CUTE_STATIC_ASSERT_V · 检查静态布尔表达式",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "CUTE_STATIC_ASSERT_V": "检查静态布尔表达式"
  },
  "knowledge_points": [
    "对 CuTe 静态形状的大小和轴数进行编译期断言。"
  ],
  "prerequisites": [
    "cute.layout.size",
    "cute.layout.rank",
    "cute.layout.make_shape"
  ]
}
*/
#include <cute/tensor.hpp>
using namespace cute;
int main() {
    constexpr auto shape = make_shape(_2{}, _3{});
    CUTE_STATIC_ASSERT_V(size(shape) == _6{});
    CUTE_STATIC_ASSERT_V(rank(shape) == _2{});
}
