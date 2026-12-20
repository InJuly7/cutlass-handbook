/* demo-meta
{
  "id": "cute.layout.inverse_examples",
  "learned": true,
  "title": "组合 - 左逆与右逆的四种布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "左逆分别验证紧凑布局和含 padding 布局的 shape 与 stride.",
    "右逆分别验证 Warp 线程与元素的嵌套布局和存在空洞时的连续可逆前缀."
  ],
  "prerequisites": [
    "cute.layout.left_inverse",
    "cute.layout.right_inverse"
  ]
}
*/
#include <cute/layout.hpp>

using namespace cute;

int main() {
  {
    constexpr auto L = make_layout(Shape<_16, _8>{}, Stride<_8, _1>{});
    constexpr auto Lprime = left_inverse(L);

    static_assert(Lprime == make_layout(Shape<_8, _16>{}, Stride<_16, _1>{}));
  }

  {
    constexpr auto L = make_layout(Shape<_16, _8>{}, Stride<_12, _1>{});
    constexpr auto Lprime = left_inverse(L);

    static_assert(Lprime == make_layout(Shape<_12, _16>{}, Stride<_16, _1>{}));
  }

  {
    constexpr auto L = make_layout(Shape<Shape<_2, _8>, Shape<_2, _4>>{},
                                   Stride<Stride<_32, _1>, Stride<_64, _8>>{});
    constexpr auto Lprime = right_inverse(L);

    static_assert(Lprime == make_layout(Shape<_8, _4, _2, _2>{},
                                        Stride<_2, _32, _1, _16>{}));
  }

  {
    constexpr auto L = make_layout(Shape<_16, _8>{}, Stride<_12, _1>{});
    constexpr auto Lprime = right_inverse(L);

    static_assert(Lprime == make_layout(_8{}, _16{}));
  }
}
