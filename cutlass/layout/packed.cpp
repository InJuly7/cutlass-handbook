/* demo-meta
{
  "id": "cutlass.layout.packed",
  "learned": false,
  "title": "RowMajor::packed / ColumnMajor::packed · 推导行列跨度",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "primitives": {
    "RowMajor::packed": "由矩阵形状构造连续行主序布局, 行步长等于列数",
    "ColumnMajor::packed": "构造连续列主序布局, 列步长等于行数"
  },
  "knowledge_points": [
    "RowMajor::packed 和 ColumnMajor::packed 从物理形状计算步长",
    "半精度每次访问 8 个元素, 区分 K 和 N 各自的对齐限制"
  ],
  "prerequisites": [
    "cutlass.layout.gemm_coord",
    "cute.layout.major"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/layout/matrix.h>

using cutlass::gemm::GemmCoord;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;

bool aligned(GemmCoord p) {
    auto a = Row::packed({p.m(), p.k()});
    auto b = Col::packed({p.k(), p.n()});
    auto d = Row::packed({p.m(), p.n()});
    return a.stride(0)%8 == 0 && b.stride(0)%8 == 0 && d.stride(0)%8 == 0;
}

int main() {
    assert(aligned({13,32,16}));
    assert(!aligned({13,32,17}));
    assert(!aligned({13,33,16}));
}
