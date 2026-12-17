/* demo-meta
{
  "id": "cute.tensor.compact_order",
  "learned": false,
  "title": "compact_order · 根据轴排序生成连续步长",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "compact_order": "根据轴排序生成连续步长"
  },
  "knowledge_points": [
    "用三轴非默认顺序计算连续 stride。第 1 轴的单位步长为 1，第 0 轴的步长为 3，第 2 轴为 6。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.tensor.step",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto packed = compact_order(Shape<_2,_3,_4>{}, Step<_1,_0,_2>{});
    static_assert(get<0>(packed) == 3 && get<1>(packed) == 1 && get<2>(packed) == 6);
}
