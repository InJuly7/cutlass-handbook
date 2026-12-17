/* demo-meta
{
  "id": "cutlass.numeric.float_ue4m3_t",
  "learned": false,
  "title": "float_ue4m3_t · 表示低位浮点值",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "float_ue4m3_t": "无符号 E4M3 浮点类型用于 NVFP4 的细粒度缩放因子。"
  },
  "knowledge_points": [
    "用逻辑位宽检查 8 位编码，同时验证 1.5 在该格式中可精确往返。"
  ],
  "prerequisites": [
    "cutlass.numeric.sizeof_bits_v"
  ]
}
*/
#include <cassert>
#include <cute/numeric/numeric_types.hpp>
#include <cutlass/float8.h>

int main() {
    using Encoded = cutlass::float_ue4m3_t;
    static_assert(cute::sizeof_bits_v<Encoded> == 8);
    Encoded value(1.5f);
    assert(float(value) == 1.5f);
}
