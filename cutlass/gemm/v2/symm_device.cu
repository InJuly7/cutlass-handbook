/* demo-meta
{
  "id": "cutlass.gemm.v2.symm_device",
  "learned": false,
  "title": "Symm · 构造从一侧三角区重建对称输入的运算",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Symm": "构造从一侧三角区重建对称输入的运算"
  },
  "knowledge_points": [
    "读取左操作数的下三角，并用对称性解释上半部分。验证模板选出的边与填充模式。"
  ],
  "prerequisites": [
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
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
#include <cutlass/gemm/device/symm.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm80;
using Math = cutlass::arch::OpClassTensorOp;
using Block = cutlass::gemm::GemmShape<64,64,16>;
using Warp = cutlass::gemm::GemmShape<32,32,16>;
using Inst = cutlass::gemm::GemmShape<8,8,4>;
using End = cutlass::epilogue::thread::LinearCombination<double,1,double,double>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Multiply = cutlass::arch::OpMultiplyAdd;
int main() {
    using Op = cutlass::gemm::device::Symm<double,Col,cutlass::SideMode::kLeft,cutlass::FillMode::kLower,
        double,Col,double,Col,double,Math,Arch,Block,Warp,Inst,End,Grid,4,1,1,false,Multiply>;
    static_assert(Op::kSideModeA==cutlass::SideMode::kLeft && Op::kFillModeA==cutlass::FillMode::kLower);
}
