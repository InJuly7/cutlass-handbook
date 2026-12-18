/* demo-meta
{
  "id": "cutlass.layout.fast_divmod_divide",
  "learned": false,
  "title": "FastDivmod::divide · 用 divide 接口求商",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "FastDivmod::divide": "用 divide 接口求商"
  },
  "knowledge_points": [
    "固定除数 5，14 的商为 2。"
  ],
  "prerequisites": [
    "cutlass.layout.fast_divmod"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/fast_math.h>
using FastDivmod = cutlass::FastDivmod;
int main() {
    static_assert(std::is_member_pointer_v<decltype(&FastDivmod::divide)>);
    FastDivmod split(5);
    assert(split.divide(14) == 2);
}
