/* demo-meta
{
  "id": "cutlass.numeric.cutlass_is_complex",
  "learned": false,
  "title": "cutlass::is_complex · 在编译期识别 CUTLASS 复数",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::is_complex": "在编译期识别 CUTLASS 复数"
  },
  "knowledge_points": [
    "一个复数类型和一个实标量分别走不同的编译期分支。"
  ],
  "prerequisites": [
    "cutlass.numeric.complex_number"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/complex.h>

int main() {
    static_assert(cutlass::is_complex<cutlass::complex<float>>::value);
    static_assert(!cutlass::is_complex<float>::value);
}
