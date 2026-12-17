/* demo-meta
{
  "id": "cute.tensor.make_step",
  "learned": false,
  "title": "make_step · 构造布局的步进控制元组",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_step": "构造布局的步进控制元组"
  },
  "knowledge_points": [
    "构造轴顺序 (1,0)，验证它同时保留两项的编译期常量类型和值。"
  ],
  "prerequisites": [
    "cute.tensor.step",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto order = make_step(_1{},_0{});
    static_assert(std::is_same_v<std::remove_cv_t<std::remove_reference_t<decltype(get<0>(order))>>, _1>);
    static_assert(get<0>(order) == 1 && get<1>(order) == 0);
}
