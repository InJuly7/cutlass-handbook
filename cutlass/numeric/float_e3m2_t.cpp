/* demo-meta
{
  "id": "cutlass.numeric.float_e3m2_t",
  "learned": false,
  "title": "float_e3m2_t · 表示低位浮点值",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "float_e3m2_t": "E3M2 用三位指数和两位显式尾数表示 FP6 元素。"
  },
  "knowledge_points": [
    "用逻辑位宽检查 6 位编码，同时验证 1.75 在该格式中可精确往返。"
  ],
  "prerequisites": [
    "cutlass.numeric.sizeof_bits_v"
  ]
}
*/
#include <cassert>
#include <cute/numeric/numeric_types.hpp>
#include <cutlass/float_subbyte.h>

int main() {
    using Encoded = cutlass::float_e3m2_t;
    static_assert(cute::sizeof_bits_v<Encoded> == 6);
    Encoded value(1.75f);
    assert(float(value) == 1.75f);
}
