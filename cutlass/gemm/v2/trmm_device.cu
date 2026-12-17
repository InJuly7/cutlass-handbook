/* demo-meta
{
  "id": "cutlass.gemm.v2.trmm_device",
  "learned": false,
  "title": "Trmm · 构造左侧非单位下三角矩阵乘法",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Trmm": "构造左侧非单位下三角矩阵乘法"
  },
  "knowledge_points": [
    "核对设备接口读取左操作数的下三角。尾处理仅使用 alpha 缩放乘积。"
  ],
  "prerequisites": [
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.scale_type",
    "cutlass.gemm.sm80",
    "cutlass.layout.diag_type",
    "cutlass.layout.fill_mode",
    "cutlass.layout.side_mode"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/trmm.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm80;
using Math = cutlass::arch::OpClassTensorOp;
using Block = cutlass::gemm::GemmShape<64,64,16>;
using Warp = cutlass::gemm::GemmShape<32,32,16>;
using Inst = cutlass::gemm::GemmShape<8,8,4>;
using End = cutlass::epilogue::thread::LinearCombination<double,1,double,double,cutlass::epilogue::thread::ScaleType::OnlyAlphaScaling>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Multiply = cutlass::arch::OpMultiplyAdd;
int main() {
    using Op = cutlass::gemm::device::Trmm<double,Col,cutlass::SideMode::kLeft,cutlass::FillMode::kLower,
        cutlass::DiagType::kNonUnit,double,Col,double,Col,double,Math,Arch,Block,Warp,Inst,
        End,Grid,4,1,1,false,Multiply>;
    static_assert(Op::kSideMode==cutlass::SideMode::kLeft && Op::kFillMode==cutlass::FillMode::kLower);
}
