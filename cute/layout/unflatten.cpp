/* demo-meta
{
  "id": "cute.layout.unflatten",
  "learned": false,
  "title": "unflatten · 恢复扁平布局的分层模式",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "unflatten": "恢复扁平布局的分层模式"
  },
  "knowledge_points": [
    "用形状模板把三个扁平模式括成两层，逐一比较线性偏移。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.stride_type",
    "cute.layout.make_layout",
    "cute.layout.rank"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto flat = make_layout(Shape<_2,_3,_4>{}, Stride<_1,_2,_6>{});
    constexpr auto nested = unflatten(flat, Shape<Shape<_2,_3>,_4>{});
    static_assert(rank(nested) == 2 && rank<0>(nested) == 2);
    for (int i=0; i<24; ++i) assert(flat(i) == nested(i));
}
