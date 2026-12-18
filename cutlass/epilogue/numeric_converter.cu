/* demo-meta
{
  "id": "cutlass.epilogue.numeric_converter",
  "learned": false,
  "title": "NumericConverter · 转换一个元素并选择舍入方式",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "NumericConverter": "以目标类型、源类型、舍入模式实例化单元素转换."
  },
  "knowledge_points": [
    "同一个非整数 1.75 朝零得到 1, 舍入到最近整数得到 2."
  ],
  "prerequisites": [
    "cutlass.epilogue.round_style"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/numeric_conversion.h>

using namespace cute;

int main() {
    using Round = cutlass::FloatRoundStyle;
    auto trunc = cutlass::NumericConverter<int, float, Round::round_toward_zero>{};
    auto nearest = cutlass::NumericConverter<int, float, Round::round_to_nearest>{};
    assert(trunc(1.75f) == 1 && nearest(1.75f) == 2);
}
