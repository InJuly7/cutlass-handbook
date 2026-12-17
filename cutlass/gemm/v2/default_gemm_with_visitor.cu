/* demo-meta
{
  "id": "cutlass.gemm.v2.default_gemm_with_visitor",
  "learned": false,
  "title": "DefaultGemmWithVisitor · 为旧版通用 GEMM 选择 visitor 尾处理",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultGemmWithVisitor": "为旧版通用 GEMM 选择 visitor 尾处理"
  },
  "knowledge_points": [
    "将读取累加器并写入辅助输出的尾处理树传给 SM80 GEMM，验证所得主循环和参数类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.complex_transform",
    "cutlass.epilogue.round_style",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.v2.output_tile_thread_layout",
    "cute.layout.shape",
    "cutlass.gemm.sm80",
    "cutlass.gemm.v2.sm80_evt_tree",
    "cute.layout.stride_type",
    "cutlass.gemm.v2.sm80_visitor_acc_fetch",
    "cutlass.gemm.v2.sm80_visitor_aux_store",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm_universal.h>

using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm80;
using Math = cutlass::arch::OpClassTensorOp;
using Block = cutlass::gemm::GemmShape<128,128,32>;
using Warp = cutlass::gemm::GemmShape<64,64,32>;
using Inst = cutlass::gemm::GemmShape<16,8,16>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Multiply = cutlass::arch::OpMultiplyAdd;
namespace visits = cutlass::epilogue::threadblock;
using ThreadMap = visits::OutputTileThreadLayout<Block,Warp,float,4,1>;
using Striding = cute::Stride<int64_t,cute::_1,int64_t>;
using Store = visits::VisitorAuxStore<ThreadMap,float,cutlass::FloatRoundStyle::round_to_nearest,Striding>;
using Output = visits::Sm80EVT<Store,visits::VisitorAccFetch>;
int main() {
    using Op = cutlass::gemm::kernel::DefaultGemmWithVisitor<
        H,Row,cutlass::ComplexTransform::kNone,8,H,Col,cutlass::ComplexTransform::kNone,8,
        float,Row,4,float,float,Math,Arch,Block,Warp,Inst,Output,Grid,3,Multiply>;
    using Kernel = typename Op::GemmKernel;
    static_assert(Kernel::Mma::Shape::kK==Block::kK);
    static_assert(sizeof(typename Kernel::Arguments)>0);
}
