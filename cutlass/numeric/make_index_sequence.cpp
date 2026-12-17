/* demo-meta
{
  "id": "cutlass.numeric.make_index_sequence",
  "learned": false,
  "title": "cutlass::make_index_sequence · 生成从零到上界之前的编译期下标",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::make_index_sequence": "生成从零到上界之前的编译期下标"
  },
  "knowledge_points": [
    "对 N=4 验证类型包含 0、1、2、3，供模板参数包展开使用。"
  ],
  "prerequisites": [
    "cutlass.numeric.index_sequence"
  ]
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
    using Indices = cutlass::make_index_sequence<4>;
    static_assert(std::is_same_v<Indices,cutlass::index_sequence<0,1,2,3>>);
}
