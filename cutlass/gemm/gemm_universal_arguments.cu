/* demo-meta
{
  "id": "cutlass.gemm.gemm_universal_arguments",
  "learned": false,
  "title": "GemmUniversal::Arguments · 绑定通用 GEMM 的批次地址",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversal::Arguments": "将调用模式、问题形状、批次数和四个矩阵的地址与步长绑定到一次设备 GEMM."
  },
  "knowledge_points": [
    "验证批次步长与矩阵行步长独立保存. A 的两批数据之间留有填充, B 的零批次步长让两批引用同一地址."
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_universal"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/device/gemm_universal.h>

using Row = cutlass::layout::RowMajor;
using GemmUniversal = cutlass::gemm::device::GemmUniversal<float, Row, float, Row, float, Row>;

int main() {
    float a[14]{}, b[12]{}, c[16]{}, d[16]{};
    GemmUniversal::Arguments args(cutlass::gemm::GemmUniversalMode::kBatched,
                         {2, 4, 3}, 2, {1.f, 0.f}, a, b, c, d,
                         8, 0, 8, 8, 3, 4, 4, 4);
    assert(args.mode == cutlass::gemm::GemmUniversalMode::kBatched);
    assert(args.batch_count == 2);
    assert(args.problem_size.m() == 2 && args.problem_size.n() == 4);
    assert(args.problem_size.k() == 3);
    assert(args.ptr_A == a && args.ptr_B == b && args.ptr_C == c && args.ptr_D == d);
    assert(args.batch_stride_A == 8 && args.lda == 3);
    assert(args.batch_stride_B == 0 && args.ldb == 4);
    assert(args.batch_stride_C == 8 && args.batch_stride_D == 8);
}
