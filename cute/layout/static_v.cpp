/* demo-meta
{
  "id": "cute.layout.static_v",
  "learned": false,
  "title": "CUTE_STATIC_V - 从静态表达式读取编译期整数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "CUTE_STATIC_V": "从静态表达式读取编译期整数"
  },
  "knowledge_points": [
    "形状中两个轴相乘得到静态大小, 可作为普通 constexpr 整数使用."
  ],
  "prerequisites": [
    "cute.layout.size",
    "cute.layout.make_shape",
    "cute.layout.int"
  ]
}
*/
#include <cute/tensor.hpp>
using namespace cute;
int main() {
    constexpr auto shape = make_shape(_2{}, _3{});
    constexpr int count = CUTE_STATIC_V(size(shape));
    static_assert(count == 6);
}
