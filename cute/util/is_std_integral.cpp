/* demo-meta
{
  "id": "cute.util.is_std_integral",
  "learned": false,
  "title": "is_std_integral · 辨别标准整数类型",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_std_integral": "辨别标准整数类型"
  },
  "knowledge_points": [
    "接受普通整数和带 const 的整数. CuTe 自身的整数常量包装类型不属于该集合."
  ],
  "prerequisites": [
    "cute.layout.int"
  ]
}
*/
#include <cute/numeric/integral_constant.hpp>

int main() {
    static_assert(cute::is_std_integral<int>::value);
    static_assert(cute::is_std_integral<unsigned const>::value);
    static_assert(!cute::is_std_integral<cute::Int<3>>::value);
}
