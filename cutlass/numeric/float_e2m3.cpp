/* demo-meta
{
  "id": "cutlass.numeric.float_e2m3",
  "learned": false,
  "title": "float_e2m3_t · 检查低精度浮点格式的位宽和可表示值",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "float_e2m3_t": "检查低精度浮点格式的位宽和可表示值"
  },
  "knowledge_points": [
    "类型的逻辑位宽为 6。用两个可精确表示的数验证 float 构造与转换。"
  ],
  "prerequisites": [
    "cutlass.numeric.sizeof_bits"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/float_subbyte.h>

int main() {
    using T = cutlass::float_e2m3_t;
    static_assert(cutlass::sizeof_bits<T>::value == 6);
    const T a(1.25f);
    const T b(-0.5f);
    assert(float(a)==1.25f && float(b)==-0.5f);
}
