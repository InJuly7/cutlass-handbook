/* demo-meta
{
  "id": "cute.layout.is_constant",
  "learned": false,
  "title": "cute::is_constant · 区分静态整数与运行时值",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::is_constant": "判断类型是否携带指定的编译期整数，接收引用和 const 修饰。"
  },
  "knowledge_points": [
    "运行时整数与静态 _1 数值相同，只有静态类型符合谓词。"
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cute/numeric/integral_constant.hpp>

int main() {
    static_assert(cute::is_constant<1, cute::_1>::value);
    static_assert(cute::is_constant<1, const cute::_1&>::value);
    static_assert(!cute::is_constant<1, cute::_2>::value);
    static_assert(!cute::is_constant<1, int>::value);
}
