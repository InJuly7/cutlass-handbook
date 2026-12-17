/* demo-meta
{
  "id": "cute.layout.compact_col_major",
  "learned": false,
  "title": "compact_col_major · 计算连续列优先步长",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "compact_col_major": "计算连续列优先步长"
  },
  "knowledge_points": [
    "将 2×3 的形状映射为连续步长 (1,2)，逐轴比较。"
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
    constexpr auto packed = compact_col_major(Shape<_2,_3>{});
    static_assert(get<0>(packed) == 1 && get<1>(packed) == 2);
}
