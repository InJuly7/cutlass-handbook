/* demo-meta
{
  "id": "cutlass.library.complex_transform",
  "learned": false,
  "title": "cutlass::library::ComplexTransform · 指定库操作数的共轭标记",
  "standard": "c++17",
  "section": "cutlass/library",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::library::ComplexTransform": "用于 CUTLASS Library 运行期描述, 按操作数表达取共轭或直接使用复数值."
  },
  "knowledge_points": [
    "同一个复数按两种标记读取时实部相同, 虚部互为相反数."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <complex>
#include <cutlass/library/types.h>

std::complex<float> transform_value(std::complex<float> value,
                                    cutlass::library::ComplexTransform mode) {
    return mode == cutlass::library::ComplexTransform::kConjugate ? std::conj(value) : value;
}

int main() {
    using Mode = cutlass::library::ComplexTransform;
    std::complex<float> value{2, 3};
    assert(transform_value(value, Mode::kNone) == value);
    assert(transform_value(value, Mode::kConjugate) == std::complex<float>(2, -3));
}
