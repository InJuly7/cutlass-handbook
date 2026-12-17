/* demo-meta
{
  "id": "cutlass.layout.fill_mode",
  "learned": false,
  "title": "cutlass::FillMode · 选择矩阵覆盖的三角区",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::FillMode": "在 BLAS 参数中声明覆盖完整矩阵、上三角、下三角或对角线."
  },
  "knowledge_points": [
    "用库的三角边界比较器核对下三角接受行号大于列号的坐标, 上三角接受相反坐标, 两者都包含对角线."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/blas3.h>

int main() {
    using Mode = cutlass::FillMode;
    using Lower = cutlass::TrMatrixCompareOp<Mode::kLower>::Type;
    using Upper = cutlass::TrMatrixCompareOp<Mode::kUpper>::Type;
    assert(Lower{}(2, 0) && !Lower{}(0, 2));
    assert(Upper{}(0, 2) && !Upper{}(2, 0));
    assert(Lower{}(1, 1) && Upper{}(1, 1));
    static_assert(Mode::kFull != Mode::kInvalid);
}
