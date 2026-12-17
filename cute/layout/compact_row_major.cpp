/* demo-meta
{
  "id": "cute.layout.compact_row_major",
  "learned": false,
  "title": "compact_row_major · 计算连续行优先步长",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "compact_row_major": "计算连续行优先步长"
  },
  "knowledge_points": [
    "将 2×3 的形状映射为连续步长 (3,1)，逐轴比较。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto packed = compact_row_major(Shape<_2,_3>{});
    static_assert(get<0>(packed) == 3 && get<1>(packed) == 1);
}
