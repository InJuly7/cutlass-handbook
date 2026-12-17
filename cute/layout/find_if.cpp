/* demo-meta
{
  "id": "cute.layout.find_if",
  "learned": false,
  "title": "cute::find_if · 寻找第一个符合静态谓词的轴",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::find_if": "按顺序评估谓词的编译期真值，返回首个匹配的静态下标。"
  },
  "knowledge_points": [
    "在步长 (1, 0, 8) 中定位首个既非 0 也非 1 的步长，再验证全部不匹配时返回元组长度。"
  ],
  "prerequisites": [
    "cute.layout.make_stride",
    "cute.layout.is_constant"
  ]
}
*/
#include <cute/layout.hpp>

int main() {
    constexpr auto non_unit = [](auto entry) {
        return !cute::is_constant<0, decltype(entry)>{} && !cute::is_constant<1, decltype(entry)>{};
    };
    constexpr auto step = cute::make_stride(cute::_1{}, cute::_0{}, cute::_8{});
    constexpr auto zeros = cute::make_stride(cute::_0{}, cute::_0{});
    static_assert(cute::find_if(step, non_unit) == 2);
    static_assert(cute::find_if(zeros, non_unit) == 2);
}
