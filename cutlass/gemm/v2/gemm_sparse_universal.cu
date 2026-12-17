/* demo-meta
{
  "id": "cutlass.gemm.v2.gemm_sparse_universal",
  "learned": false,
  "title": "GemmSparseUniversal · 构造接收稀疏元数据的旧版通用 GEMM",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmSparseUniversal": "构造接收稀疏元数据的旧版通用 GEMM"
  },
  "knowledge_points": [
    "用 SM80 INT4 输入构造 2:4 结构化稀疏内核，并核对公开稀疏压缩比例常量。"
  ],
  "prerequisites": [
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.sm80",
    "cutlass.numeric.int4"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_sparse_universal.h>
#include <cutlass/epilogue/thread/linear_combination.h>

int main() {
    using I = cutlass::int4b_t;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using End = cutlass::epilogue::thread::LinearCombination<int32_t,4,int32_t,int32_t>;
    using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
    using Op = cutlass::gemm::device::GemmSparseUniversal<I,Row,I,Col,int32_t,Row,int32_t,
        cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,cutlass::gemm::GemmShape<128,128,256>,
        cutlass::gemm::GemmShape<64,64,256>,cutlass::gemm::GemmShape<16,8,128>,End,Grid,3>;
    static_assert(Op::kSparse==2);
    static_assert(sizeof(typename Op::Arguments)>0);
}
