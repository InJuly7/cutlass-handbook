/* demo-meta
{
  "id": "cutlass.gemm.mx_float8_t",
  "learned": false,
  "title": "mx_float8_t · 绑定数据类型与缩放类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "mx_float8_t": "为主循环构建器同时提供 MXFP8 的数据元素类型与缩放因子类型。"
  },
  "knowledge_points": [
    "核对 DataType 为 float_e4m3_t，ScaleFactorType 为 float_ue8m0_t。"
  ],
  "prerequisites": [
    "cute.arch.float_e4m3",
    "cutlass.numeric.float_ue8m0_t"
  ]
}
*/
#include <type_traits>
#include <cutlass/float8.h>

int main() {
    using Format = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
    static_assert(std::is_same_v<typename Format::DataType, cutlass::float_e4m3_t>);
    static_assert(std::is_same_v<typename Format::ScaleFactorType, cutlass::float_ue8m0_t>);
}
