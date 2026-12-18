/* demo-meta
{
  "id": "cutlass.layout.fast_divmod_div",
  "learned": false,
  "title": "FastDivmod::div · 用预计算除数求商",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "FastDivmod::div": "用预计算除数求商"
  },
  "knowledge_points": [
    "固定除数 5，13 的商为 2。"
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
    static_assert(std::is_member_pointer_v<decltype(&FastDivmod::div)>);
    FastDivmod split(5);
    assert(split.div(13) == 2);
}
