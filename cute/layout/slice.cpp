/* demo-meta
{
  "id": "cute.layout.slice",
  "learned": false,
  "title": "cute::slice · 用局部坐标选出布局中的保留轴",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::slice": "用局部坐标选出布局中的保留轴"
  },
  "knowledge_points": [
    "核对平面和嵌套布局的切片。保留轴沿用原步长，固定坐标带来的起点偏移由调用方单独处理。"
  ],
  "prerequisites": [
    "cute.layout.underscore",
    "cute.layout.make_tuple",
    "cute.layout.make_stride",
    "cute.layout.int"
  ]
}
*/
#include <cute/layout.hpp>

int main() {
    {
        constexpr auto flat = cute::make_layout(
            cute::make_shape(cute::_2{}, cute::_3{}),
            cute::make_stride(cute::_1{}, cute::_4{}));
        constexpr auto column = cute::slice(cute::make_tuple(cute::Underscore{}, 1), flat);
        static_assert(cute::size(column) == 2);
        static_assert(column(1) == 1);
        static_assert(flat(1, 1) == flat(0, 1) + column(1));
    }

    constexpr auto full = cute::make_layout(
        cute::make_shape(cute::make_shape(cute::_2{}, cute::_3{}),
                         cute::make_shape(cute::_4{}, cute::_2{})),
        cute::make_stride(cute::make_stride(cute::_1{}, cute::_2{}),
                          cute::make_stride(cute::_6{}, cute::_24{})));
    constexpr auto selectors = cute::make_tuple(
        cute::make_tuple(cute::Underscore{}, cute::_1{}),
        cute::make_tuple(cute::Underscore{}, cute::_1{}));
    constexpr auto sliced = cute::slice(selectors, full);
    static_assert(cute::size<0>(sliced) == 2);
    static_assert(cute::size<1>(sliced) == 4);
    static_assert(sliced(0, 0) == 0);
    static_assert(sliced(1, 3) == 19);
    constexpr auto source_anchor = full(cute::make_tuple(cute::make_tuple(0, 1), cute::make_tuple(0, 1)));
    constexpr auto source_endpoint = full(cute::make_tuple(cute::make_tuple(1, 1), cute::make_tuple(3, 1)));
    static_assert(source_anchor == 26);
    static_assert(source_endpoint == source_anchor + sliced(1, 3));
}
