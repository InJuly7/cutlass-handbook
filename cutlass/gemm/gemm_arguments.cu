/* demo-meta
{
  "id": "cutlass.gemm.gemm_arguments",
  "learned": false,
  "title": "Gemm::Arguments · 绑定形状和步长",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Gemm::Arguments": "将问题形状、矩阵引用和缩放因子打包为一次调用的参数"
  },
  "knowledge_points": [
    "形状按 M,N,K 排列, 两个列主序输入分别使用 M 和 K 作为主维步长."
  ],
  "prerequisites": [
    "cutlass.gemm.device_gemm",
    "cutlass.layout.gemm_coord"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/device/gemm.h>

using Col = cutlass::layout::ColumnMajor;
using Gemm = cutlass::gemm::device::Gemm<float, Col, float, Col, float, Col>;

int main() {
    float a[6]{}, b[12]{}, c[8]{};
    Gemm::Arguments args({2,4,3}, {a,2}, {b,3}, {c,2}, {c,2}, {2.f,-1.f});

    assert(args.problem_size.m() == 2 && args.problem_size.n() == 4);
    assert(args.problem_size.k() == 3);
    assert(args.ref_A.stride(0) == 2 && args.ref_B.stride(0) == 3);
}
