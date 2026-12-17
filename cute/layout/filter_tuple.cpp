/* demo-meta
{
  "id": "cute.layout.filter_tuple",
  "learned": false,
  "title": "filter_tuple · 根据返回的子元组保留或扩展元素",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "filter_tuple": "根据返回的子元组保留或扩展元素"
  },
  "knowledge_points": [
    "逐元素映射为零个或多个元素并拼接. 一个负值被过滤, 一个正值扩展为两项."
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
    auto result = cute::filter_tuple(cute::make_tuple(cute::Int<-2>{}, cute::Int<3>{}), [](auto value) {
        if constexpr (decltype(value)::value < 0) return cute::make_tuple();
        else return cute::make_tuple(value, value + cute::Int<1>{});
    });
    static_assert(cute::get<0>(result) == 3 && cute::get<1>(result) == 4);
}
