/* demo-meta
{
  "id": "cutlass.numeric.real_type",
  "learned": false,
  "title": "RealType · 读取标量或复数的实分量类型",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "RealType": "普通浮点数得到自身类型。CUTLASS 复数得到其分量类型。"
  },
  "knowledge_points": [
    "用编译期断言核对 float、complex<float> 和 complex<double>。"
  ],
  "prerequisites": [
    "cutlass.numeric.complex_number"
  ]
}
*/
#include <type_traits>
#include <cutlass/complex.h>
#include <cutlass/real.h>

int main() {
    static_assert(std::is_same_v<cutlass::RealType<float>::Type, float>);
    static_assert(std::is_same_v<cutlass::RealType<cutlass::complex<float>>::Type, float>);
    static_assert(std::is_same_v<cutlass::RealType<cutlass::complex<double>>::Type, double>);
}
