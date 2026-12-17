/* demo-meta
{
  "id": "cute.layout.is_tuple_v",
  "learned": false,
  "title": "is_tuple_v · 区分单个模式与 CuTe 元组",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_tuple_v": "区分单个模式与 CuTe 元组"
  },
  "knowledge_points": [
    "整数维度与只含这个维度的 rank-1 元组是两种类型，只有后者通过该判定。"
  ],
  "prerequisites": [
    "cute.layout.shape"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    static_assert(!is_tuple_v<_4>);
    static_assert(is_tuple_v<Shape<_4>>);
    static_assert(is_tuple_v<Shape<Shape<_2,_3>,_4>>);
}
