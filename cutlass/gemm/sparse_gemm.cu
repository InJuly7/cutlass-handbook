/* demo-meta
{
  "id": "cutlass.gemm.sparse_gemm",
  "learned": false,
  "title": "SparseGemm · 读取结构化稀疏操作的压缩率",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SparseGemm": "设备接口为压缩 A 输入配套读取元数据, 再与稠密 B 相乘."
  },
  "knowledge_points": [
    "对 2:4 结构化稀疏, 稀疏因子是 2. 逻辑 K 为 64 时 A 的压缩 K 为 32."
  ],
  "prerequisites": [
    "cutlass.gemm.sm80",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.device_gemm",
    "cutlass.numeric.half_t",
    "cutlass.gemm.gemm_shape"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_sparse.h>

using namespace cute;

int main() {
    using Half = cutlass::half_t;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Op = cutlass::gemm::device::SparseGemm<Half, Row, Half, Col, float, Row,
        float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128,128,64>, cutlass::gemm::GemmShape<64,64,64>,
    cutlass::gemm::GemmShape<16,8,32>>;
    static_assert(Op::kSparse == 2);
    static_assert(64 / Op::kSparse == 32);
    static_assert(Op::kMetaSizeInBits > 0);
}
