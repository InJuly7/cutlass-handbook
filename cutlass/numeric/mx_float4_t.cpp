/* demo-meta
{
  "id": "cutlass.numeric.mx_float4_t",
  "learned": false,
  "title": "mx_float4_t · 绑定数据类型与缩放类型",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "mx_float4_t": "为主循环构建器同时提供 MXFP4 的数据元素类型与缩放因子类型。"
  },
  "knowledge_points": [
    "核对 DataType 为 float_e2m1_t，ScaleFactorType 为 float_ue8m0_t。"
  ],
  "prerequisites": [
    "cutlass.numeric.float_e2m1_t",
    "cutlass.numeric.float_ue8m0_t"
  ]
}
*/
#include <type_traits>
#include <cutlass/float_subbyte.h>

int main() {
    using Format = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    static_assert(std::is_same_v<typename Format::DataType, cutlass::float_e2m1_t>);
    static_assert(std::is_same_v<typename Format::ScaleFactorType, cutlass::float_ue8m0_t>);
}
