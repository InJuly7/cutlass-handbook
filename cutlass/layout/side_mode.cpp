/* demo-meta
{
  "id": "cutlass.layout.side_mode",
  "learned": false,
  "title": "cutlass::SideMode · 指定三角矩阵位于乘积哪一侧",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::SideMode": "为 TRMM/SYMM 这类运算区分左侧或右侧的特殊矩阵."
  },
  "knowledge_points": [
    "核对 CUTLASS 翻转操作数次序时将左右标签互换."
  ],
  "prerequisites": []
}
*/
#include <cutlass/blas3.h>

int main() {
    using Side = cutlass::SideMode;
    static_assert(cutlass::InvertSideMode<Side::kLeft>::mode == Side::kRight);
    static_assert(cutlass::InvertSideMode<Side::kRight>::mode == Side::kLeft);
    static_assert(Side::kInvalid != Side::kLeft);
}
