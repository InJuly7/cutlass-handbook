/* demo-meta
{
  "id": "cute.layout.remove",
  "learned": false,
  "title": "remove · 按索引移除一项",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "remove": "按索引移除一项"
  },
  "knowledge_points": [
    "移除第二项, 校验幸存元素的顺序和类型."
  ],
  "prerequisites": [
    "cute.layout.make_tuple"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/algorithm/tuple_algorithms.hpp>

int main() {
    auto rest = cute::remove<1>(cute::make_tuple(4, 'x', 2.5));
    static_assert(std::is_same_v<decltype(rest), decltype(cute::make_tuple(0, 0.0))>);
    assert(cute::get<0>(rest) == 4 && cute::get<1>(rest) == 2.5);
}
