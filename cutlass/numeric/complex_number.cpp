/* demo-meta
{
  "id": "cutlass.numeric.complex_number",
  "learned": false,
  "title": "cutlass::complex · 表示实部和虚部并执行复数乘法",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::complex": "表示实部和虚部并执行复数乘法"
  },
  "knowledge_points": [
    "检查 (2+3i)×(4−i) 的实部 11 和虚部 10。"
  ],
  "prerequisites": []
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
    cutlass::complex<float> x(2.f,3.f);
    cutlass::complex<float> y(4.f,-1.f);
    const auto result=x*y;
    assert(result.real()==11.f && result.imag()==10.f);
}
