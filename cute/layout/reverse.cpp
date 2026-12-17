/* demo-meta
{
  "id": "cute.layout.reverse",
  "learned": false,
  "title": "reverse · 反转顶层模式的顺序",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "reverse": "重排元组的顶层元素, 每项所含的子模式保持原有结构和顺序."
  },
  "knowledge_points": [
    "反转包含嵌套模式和普通模式的元组, 比较前后深层值."
  ],
  "prerequisites": [
    "cute.layout.make_tuple",
    "cute.layout.get"
  ]
}
*/
#include <cute/int_tuple.hpp>

int main() {
    using namespace cute;
    constexpr auto start = make_tuple(make_tuple(_2{}, _3{}), _5{});
    constexpr auto reordered = reverse(start);
    static_assert(get<0>(reordered) == 5);
    static_assert(get<1>(reordered) == get<0>(start));
    static_assert(get<0>(get<1>(reordered)) == 2);
}
