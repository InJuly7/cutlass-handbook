/* demo-meta
{
  "id": "cutlass.gemm.v2.gemm_universal_broadcast",
  "learned": false,
  "title": "GemmUniversalWithBroadcast · 构造支持广播和残差尾处理的通用 GEMM",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversalWithBroadcast": "构造支持广播和残差尾处理的通用 GEMM"
  },
  "knowledge_points": [
    "将两路残差运算作为尾处理传入经典 GEMM 的设备适配器。"
  ],
  "prerequisites": [
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.v2.linear_combination_residual_block",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
    "cutlass.numeric.identity_activation",
    "cutlass.numeric.half_t",
    "cutlass.epilogue.plus"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/epilogue/thread/activation.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_universal_with_broadcast.h>
#include <cutlass/epilogue/thread/linear_combination_residual_block.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm80;
using Math = cutlass::arch::OpClassTensorOp;
using Block = cutlass::gemm::GemmShape<128,128,32>;
using Warp = cutlass::gemm::GemmShape<64,64,32>;
using Inst = cutlass::gemm::GemmShape<16,8,16>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Residual = cutlass::epilogue::thread::LinearCombinationResidualBlock<
    float,float,float,float,4,cutlass::epilogue::thread::Identity,cutlass::plus,
    cutlass::epilogue::thread::Identity,cutlass::plus>;
int main() {
    using Op = cutlass::gemm::device::GemmUniversalWithBroadcast<H,Row,H,Col,float,Row,float,Math,Arch,
        Block,Warp,Inst,Residual,Grid,4,8,8>;
    static_assert(std::is_same_v<typename Op::EpilogueOutputOp,Residual>);
    static_assert(sizeof(typename Op::Arguments)>0);
}
