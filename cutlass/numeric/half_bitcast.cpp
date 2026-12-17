/* demo-meta
{
  "id": "cutlass.numeric.half_bitcast",
  "learned": false,
  "title": "cutlass::half_t::bitcast · 按原始位构造半精度数",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::half_t::bitcast": "直接解释 16 位 IEEE binary16 编码，无需先构造 float 数值。"
  },
  "knowledge_points": [
    "编码 0x3e00 表示 1.5，0xc000 表示 -2。"
  ],
  "prerequisites": [
    "cutlass.numeric.half_t"
  ]
}
*/
#include <cutlass/half.h>
#include <cassert>

int main() {
    auto one_and_half = cutlass::half_t::bitcast(0x3e00);
    auto minus_two = cutlass::half_t::bitcast(0xc000);
    assert(float(one_and_half) == 1.5f);
    assert(float(minus_two) == -2.0f);
}
