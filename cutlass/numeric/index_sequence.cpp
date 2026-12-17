/* demo-meta
{
  "id": "cutlass.numeric.index_sequence",
  "learned": false,
  "title": "cutlass::index_sequence · 用类型携带编译期下标包",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::index_sequence": "用类型携带编译期下标包"
  },
  "knowledge_points": [
    "在不需要运行期数组的情况下区分不同的下标包，并检查相同下标产生同一类型。"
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
#include <cutlass/numeric_types.h>

int main() {
    using Indices = cutlass::index_sequence<2,4,5>;
    static_assert(std::is_same_v<Indices,cutlass::index_sequence<2,4,5>>);
    static_assert(!std::is_same_v<Indices,cutlass::index_sequence<0,1,2>>);
}
