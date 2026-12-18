/* demo-meta
{
  "id": "cutlass.gemm.v2.sparse_gemm_with_visitor_kernel",
  "learned": false,
  "title": "SparseGemmWithVisitor::GemmKernel · 读取设备包装器选定的内核",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SparseGemmWithVisitor::GemmKernel": "公开设备包装器选择的内核类型."
  },
  "knowledge_points": [
    "验证 INT4 稀疏内核保留设备包装器公开的 2:4 稀疏比例。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.sparse_gemm_with_visitor"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_sparse_with_visitor.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm_sparse_universal.h>

using I = cutlass::int4b_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128,128,256>;
using Warp = cutlass::gemm::GemmShape<64,64,256>;
using Inst = cutlass::gemm::GemmShape<16,8,128>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
namespace visits = cutlass::epilogue::threadblock;
using Map = visits::OutputTileThreadLayout<Block,Warp,int32_t,4,1>;
using Store = visits::VisitorAuxStore<Map,int32_t,cutlass::FloatRoundStyle::round_to_nearest,
    cute::Stride<int64_t,cute::_1,int64_t>>;
using Output = visits::Sm80EVT<Store,visits::VisitorAccFetch>;
int main() {
    using SparseGemmWithVisitor = cutlass::gemm::device::SparseGemmWithVisitor<I,Row,I,Col,int32_t,Row,int32_t,
        cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,Block,Warp,Inst,Output,Grid,
        3,32,32,cutlass::arch::OpMultiplyAddSaturate>;
    using Bound = SparseGemmWithVisitor::GemmKernel;
    static_assert(Bound::kSparse == SparseGemmWithVisitor::kSparse && Bound::kSparse == 2);
}
