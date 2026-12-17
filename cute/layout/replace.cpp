/* demo-meta
{
  "id": "cute.layout.replace",
  "learned": false,
  "title": "cute::replace · 替换形状或步长的一个轴",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::replace": "按编译期下标替换一个轴，保留其他轴的值和结构。"
  },
  "knowledge_points": [
    "替换第二轴的嵌套形状，核对两侧的静态轴保持原值。"
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cute/layout.hpp>

int main() {
    constexpr auto initial = cute::make_shape(cute::_2{}, cute::_3{}, cute::_4{});
    constexpr auto nested = cute::make_shape(cute::_5{}, cute::_6{});
    constexpr auto replaced = cute::replace<1>(initial, nested);
    static_assert(replaced == cute::make_shape(cute::_2{}, nested, cute::_4{}));
    static_assert(initial == cute::make_shape(cute::_2{}, cute::_3{}, cute::_4{}));
}
