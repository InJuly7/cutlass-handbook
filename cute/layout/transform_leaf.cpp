/* demo-meta
{
  "id": "cute.layout.transform_leaf",
  "learned": false,
  "title": "transform_leaf · 变换元组叶子并保留层次",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "transform_leaf": "递归遍历元组并对每个叶子调用同一个函数, 保留输入的嵌套结构."
  },
  "knowledge_points": [
    "给所有叶子加一, 验证两个层次上的路径保持一致."
  ],
  "prerequisites": [
    "cute.layout.make_tuple",
    "cute.layout.get"
  ]
}
*/
#include <cute/algorithm/tuple_algorithms.hpp>

int main() {
    using namespace cute;
    constexpr auto input = make_tuple(make_tuple(_2{}, _3{}), _4{});
    constexpr auto output = transform_leaf(input, [](auto v) { return v + _1{}; });
    static_assert(get<0>(get<0>(output)) == 3);
    static_assert(get<1>(get<0>(output)) == 4);
    static_assert(get<1>(output) == 5);
}
