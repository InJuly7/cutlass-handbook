/* demo-meta
{
  "id": "cutlass.gemm.v2.rank_k",
  "learned": false,
  "title": "RankK · 构造只更新一侧三角区的 SYRK",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "RankK": "构造只更新一侧三角区的 SYRK"
  },
  "knowledge_points": [
    "以列主序和 FP64 构造对称秩 K 更新，检查输出配置为下三角，并验证参数类型存在。"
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
#include <cutlass/gemm/device/rank_k.h>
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
using Op = cutlass::gemm::device::RankK<
    double,Col,double,Col,cutlass::FillMode::kLower,double,Math,Arch,Block,Warp,Inst,End,Grid,
    4,1,false,Multiply,cutlass::ComplexTransform::kNone,cutlass::BlasMode::kSymmetric>;
int main() {
    static_assert(Op::kFillModeC==cutlass::FillMode::kLower);
    static_assert(sizeof(typename Op::Arguments)>0);
}
