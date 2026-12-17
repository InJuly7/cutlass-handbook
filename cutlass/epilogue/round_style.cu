/* demo-meta
{
  "id": "cutlass.epilogue.round_style",
  "learned": false,
  "title": "FloatRoundStyle · 数值转换中的舍入方向",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FloatRoundStyle": "选择舍入到最近值、朝零或其他方向."
  },
  "knowledge_points": [
    "最近值和朝零是不同的策略, 这里检查策略选择."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/numeric_conversion.h>

int main() {
    using Mode = cutlass::FloatRoundStyle;
    static_assert(Mode::round_to_nearest != Mode::round_toward_zero);
}
