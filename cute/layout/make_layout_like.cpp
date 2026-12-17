/* demo-meta
{
  "id": "cute.layout.make_layout_like",
  "learned": false,
  "title": "make_layout_like · 保留原访问顺序并压紧布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_layout_like": "保留原访问顺序并压紧布局"
  },
  "knowledge_points": [
    "原布局的列步长为 4 且存在空洞。新布局保持第一轴最快变化，并把第二轴的步长收紧为 2。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.stride_type",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto source = make_layout(Shape<_2,_3>{}, Stride<_1,_4>{});
    constexpr auto packed = make_layout_like(source);
    static_assert(source(1,2) == 9 && packed(1,2) == 5);
    static_assert(packed(1,0) == 1 && packed(0,1) == 2);
}
