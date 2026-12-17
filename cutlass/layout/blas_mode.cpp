/* demo-meta
{
  "id": "cutlass.layout.blas_mode",
  "learned": false,
  "title": "cutlass::BlasMode · 声明 BLAS 的矩阵结构",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::BlasMode": "为对称、Hermitian 或三角运算提供各自的结构标签。"
  },
  "knowledge_points": [
    "用编译期分派识别对称与 Hermitian 结构，普通 GEMM 不提供该结构保证。"
  ],
  "prerequisites": []
}
*/
#include <cutlass/blas3_types.h>
template <cutlass::BlasMode Mode>
constexpr bool uses_structured_pair() {
    return Mode == cutlass::BlasMode::kSymmetric ||
           Mode == cutlass::BlasMode::kHermitian;
}

int main() {
    static_assert(uses_structured_pair<cutlass::BlasMode::kSymmetric>());
    static_assert(uses_structured_pair<cutlass::BlasMode::kHermitian>());
    static_assert(!uses_structured_pair<cutlass::BlasMode::kGemm>());
}
