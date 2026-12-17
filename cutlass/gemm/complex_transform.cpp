/* demo-meta
{
  "id": "cutlass.gemm.complex_transform",
  "learned": false,
  "title": "ComplexTransform · 输入是否需要共轭",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ComplexTransform": "用 kNone 表示无需共轭, kConjugate 表示取共轭."
  },
  "knowledge_points": [
    "实数输入的示例选用 kNone."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/complex.h>

int main() {
    using Transform = cutlass::ComplexTransform;
    static_assert(Transform::kNone != Transform::kConjugate);
}
