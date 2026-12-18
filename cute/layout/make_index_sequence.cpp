/* demo-meta
{
  "id": "cute.layout.make_index_sequence",
  "learned": false,
  "title": "cute::make_index_sequence - 生成从零到上界之前的编译期下标",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::make_index_sequence": "生成从零到上界之前的编译期下标"
  },
  "knowledge_points": [
    "对 N=4 验证类型包含 0, 1, 2, 3, 供模板参数包展开使用."
  ],
  "prerequisites": [
    "cute.layout.index_sequence"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cute/numeric/integer_sequence.hpp>

int main() {
    using Indices = cute::make_index_sequence<4>;
    static_assert(std::is_same_v<Indices,cute::index_sequence<0,1,2,3>>);
}
