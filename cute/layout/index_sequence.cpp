/* demo-meta
{
  "id": "cute.layout.index_sequence",
  "learned": false,
  "title": "cute::index_sequence - 用类型携带编译期下标包",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::index_sequence": "用类型携带编译期下标包"
  },
  "knowledge_points": [
    "在不需要运行期数组的情况下区分不同的下标包, 并检查相同下标产生同一类型."
  ],
  "prerequisites": []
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
    using Indices = cute::index_sequence<2,4,5>;
    static_assert(std::is_same_v<Indices,cute::index_sequence<2,4,5>>);
    static_assert(!std::is_same_v<Indices,cute::index_sequence<0,1,2>>);
}
