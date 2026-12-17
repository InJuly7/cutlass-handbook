/* demo-meta
{
  "id": "cutlass.numeric.cutlass_is_subbyte",
  "learned": false,
  "title": "cutlass::is_subbyte · 按逻辑位宽区分小于字节的元素",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::is_subbyte": "按逻辑位宽区分小于字节的元素"
  },
  "knowledge_points": [
    "FP6 和 1 位掩码包括 const 修饰时仍为亚字节类型，FP8 和普通整数字节不满足该判定。"
  ],
  "prerequisites": [
    "cutlass.numeric.float_e2m3",
    "cutlass.numeric.fp8_e5m2",
    "cutlass.numeric.uint1"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/numeric_size.h>
#include <cutlass/float_subbyte.h>
#include <cutlass/integer_subbyte.h>

int main() {
    static_assert(cutlass::is_subbyte<cutlass::float_e2m3_t>::value);
    static_assert(cutlass::is_subbyte<cutlass::uint1b_t const>::value);
    static_assert(!cutlass::is_subbyte<cutlass::float_e5m2_t>::value);
    static_assert(!cutlass::is_subbyte<uint8_t>::value);
}
