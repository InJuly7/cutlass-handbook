/* demo-meta
{
  "id": "cute.layout.safe_div",
  "learned": false,
  "title": "cute::safe_div · 在整除条件下调整访问步长",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::safe_div": "用整除前提进行整数除法。静态除法保留编译期值。"
  },
  "knowledge_points": [
    "把 8 个窄元素的步长换成每组 4 个元素的步长，分别验证静态和动态输入。"
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <cute/numeric/integral_constant.hpp>

int main() {
    static_assert(cute::safe_div(cute::_8{}, cute::_4{}) == 2);
    int spacing = 12;
    assert(cute::safe_div(spacing, cute::_4{}) == 3);
}
