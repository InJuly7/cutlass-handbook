/* demo-meta
{
  "id": "cutlass.layout.diag_type",
  "learned": false,
  "title": "cutlass::DiagType · 声明三角矩阵的对角线语义",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::DiagType": "区分存储中的普通对角元素、隐式为 1 的单位对角线和内部零对角线。"
  },
  "knowledge_points": [
    "单位对角线直接取 1；普通对角线保留存储值。"
  ],
  "prerequisites": []
}
*/
#include <cutlass/blas3_types.h>
template <cutlass::DiagType Diag>
constexpr int diagonal_value(int stored) {
    if constexpr (Diag == cutlass::DiagType::kUnit)
        return 1;
    return stored;
}

int main() {
    static_assert(diagonal_value<cutlass::DiagType::kUnit>(7) == 1);
    static_assert(diagonal_value<cutlass::DiagType::kNonUnit>(7) == 7);
}
