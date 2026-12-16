/* demo-meta
{
  "id": "cutlass.grouped.strides",
  "learned": false,
  "title": "检查每组的主维步长",
  "standard": "c++17",
  "section": "cutlass/grouped",
  "kind": "host",
  "tags": [
    "TensorRT-LLM",
    "strides"
  ],
  "knowledge_points": [
    "RowMajor::packed 和 ColumnMajor::packed 从物理形状计算步长",
    "半精度每次访问 8 个元素, 区分 K 和 N 各自的对齐限制"
  ],
  "prerequisites": [
    "cutlass.scatter.segment"
  ],
  "references": [
    "https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/kernels/groupGemm.cu#L189-L205"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/layout/matrix.h>

using cutlass::gemm::GemmCoord;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;

// 这里只检查连续布局的行列跨度. 基址对齐要单独保证.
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
