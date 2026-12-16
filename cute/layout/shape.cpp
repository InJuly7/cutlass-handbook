/* demo-meta
{
  "id": "cute.layout.shape",
  "learned": false,
  "title": "Shape · 显式写出形状类型",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Shape": "指定各轴类型的元组. make_shape 根据参数推导同一种类型."
  },
  "knowledge_points": [
    "前一轴是静态长度, 后一轴是运行时整数."
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

int main() {
    using S = cute::Shape<cute::_3, int>;
    auto shape = cute::make_shape(cute::_3{}, 4);
    static_assert(std::is_same_v<S, decltype(shape)>);
}
