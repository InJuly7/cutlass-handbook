/* demo-meta
{
  "id": "cute.layout.cute_is_integral",
  "learned": false,
  "title": "cute::is_integral - 同时识别运行期整数与静态整数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::is_integral": "识别 CuTe 坐标运算可以使用的整数类型"
  },
  "knowledge_points": [
    "普通 int 与编译期常量都满足 CuTe 的整数判定. 标准整型 trait 只识别前者."
  ],
  "prerequisites": [
    "cute.layout.int"
  ]
}
*/
#include <type_traits>
#include <cute/numeric/integral_constant.hpp>

int main() {
    static_assert(cute::is_integral<int>::value);
    static_assert(cute::is_integral<cute::Int<7>>::value);
    static_assert(!std::is_integral_v<cute::Int<7>>);
    static_assert(!cute::is_integral<float>::value);
}
