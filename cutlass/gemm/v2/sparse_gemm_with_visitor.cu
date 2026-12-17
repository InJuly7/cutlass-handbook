/* demo-meta
{
  "id": "cutlass.gemm.v2.sparse_gemm_with_visitor",
  "learned": false,
  "title": "SparseGemmWithVisitor · 在结构化稀疏 GEMM 后连接 visitor",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SparseGemmWithVisitor": "在结构化稀疏 GEMM 后连接 visitor"
  },
  "knowledge_points": [
    "实例化 SM80 INT4 稀疏 GEMM，输出节点接受 INT32 累加器。核对保留下来的稀疏比例。"
  ],
  "prerequisites": [
    "cutlass.epilogue.round_style",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_saturate",
    "cutlass.gemm.v2.output_tile_thread_layout",
    "cutlass.gemm.sm80",
    "cutlass.gemm.v2.sm80_evt_tree",
    "cute.layout.stride_type",
    "cutlass.gemm.v2.sm80_visitor_acc_fetch",
    "cutlass.gemm.v2.sm80_visitor_aux_store",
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
    using Op = cutlass::gemm::device::SparseGemmWithVisitor<I,Row,I,Col,int32_t,Row,int32_t,
        cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,Block,Warp,Inst,Output,Grid,
        3,32,32,cutlass::arch::OpMultiplyAddSaturate>;
    static_assert(Op::kSparse==2);
    static_assert(sizeof(typename Op::Arguments)>0);
}
