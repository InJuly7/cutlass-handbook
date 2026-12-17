/* demo-meta
{
  "id": "cutlass.numeric.float_ue5m3",
  "learned": false,
  "title": "float_ue5m3_t · 检查低精度浮点格式的位宽和可表示值",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "float_ue5m3_t": "检查低精度浮点格式的位宽和可表示值"
  },
  "knowledge_points": [
    "类型的逻辑位宽为 8。用两个可精确表示的数验证 float 构造与转换。"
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
#include <cutlass/float8.h>

int main() {
    using T = cutlass::float_ue5m3_t;
    static_assert(cutlass::sizeof_bits<T>::value == 8);
    const T a(2.0f);
    const T b(0.25f);
    assert(float(a)==2.0f && float(b)==0.25f);
}
