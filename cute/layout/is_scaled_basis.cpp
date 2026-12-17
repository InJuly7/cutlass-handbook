/* demo-meta
{
  "id": "cute.layout.is_scaled_basis",
  "learned": false,
  "title": "is_scaled_basis · 识别带坐标基底的步长",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_scaled_basis": "判断类型能否按带坐标基底的步长处理. 恒等布局的轴步长携带坐标轴信息."
  },
  "knowledge_points": [
    "核对恒等布局的第一轴步长和普通线性布局的第一轴步长拥有不同类型标记."
  ],
  "prerequisites": [
    "cute.layout.identity_layout",
    "cute.layout.stride"
  ]
}
*/
#include <type_traits>
#include <cute/layout.hpp>

int main() {
    using namespace cute;
    auto dims = make_shape(_2{}, _3{});
    auto coordinates = make_identity_layout(dims);
    auto offsets = make_layout(dims);
    using CoordinateStep = std::decay_t<decltype(stride<0>(coordinates))>;
    using LinearStep = std::decay_t<decltype(stride<0>(offsets))>;
    static_assert(is_scaled_basis<CoordinateStep>::value);
    static_assert(!is_scaled_basis<LinearStep>::value);
}
