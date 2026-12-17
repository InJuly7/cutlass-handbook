/* demo-meta
{
  "id": "cute.layout.is_congruent",
  "learned": false,
  "title": "is_congruent · 检查两个类型的嵌套形状是否一致",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_congruent": "检查两个类型的嵌套形状是否一致"
  },
  "knowledge_points": [
    "形状和 stride 的数值可以不同。只要元组各层结构一致，编译期检查就返回 true。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.stride_type"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using ShapeType = Shape<Shape<_2,_3>,_4>;
    using Matching = Stride<Stride<_1,_2>,_6>;
    using Flat = Stride<_1,_2,_6>;
    static_assert(is_congruent<ShapeType,Matching>::value);
    static_assert(!is_congruent<ShapeType,Flat>::value);
}
