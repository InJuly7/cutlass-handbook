/* demo-meta
{
  "id": "cutlass.gemm.v2.rank_2k",
  "learned": false,
  "title": "Rank2K · 构造同时读取 A 和 B 的对称秩 2K 更新",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Rank2K": "构造同时读取 A 和 B 的对称秩 2K 更新"
  },
  "knowledge_points": [
    "构造 FP64 的 Rank2K 设备接口，检查三角区配置及双输入参数类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.complex_transform",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
    "cutlass.layout.blas_mode",
    "cutlass.layout.fill_mode"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/rank_2k.h>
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
using Op = cutlass::gemm::device::Rank2K<
    double,Col,double,Col,double,Col,cutlass::FillMode::kLower,double,Math,Arch,Block,Warp,Inst,End,Grid,
    4,1,1,false,Multiply,cutlass::ComplexTransform::kNone,cutlass::ComplexTransform::kNone,cutlass::BlasMode::kSymmetric>;
int main() {
    static_assert(Op::kFillModeC==cutlass::FillMode::kLower);
    static_assert(sizeof(typename Op::Arguments)>0);
}
