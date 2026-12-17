/* demo-meta
{
  "id": "cutlass.gemm.v2.gemm_with_k_reduction",
  "learned": false,
  "title": "GemmWithKReduction · 在 GEMM 中选择 A 或 B 的 K 轴归约",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmWithKReduction": "在 GEMM 中选择 A 或 B 的 K 轴归约"
  },
  "knowledge_points": [
    "使用相同的矩阵形状实例化两个版本，验证只切换归约轴的操作数就会生成不同的内核类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.complex_transform",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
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
#include <cutlass/gemm/device/gemm_with_k_reduction.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm80;
using Math = cutlass::arch::OpClassTensorOp;
using Block = cutlass::gemm::GemmShape<128,128,32>;
using Warp = cutlass::gemm::GemmShape<64,64,32>;
using Inst = cutlass::gemm::GemmShape<16,8,16>;
using End = cutlass::epilogue::thread::LinearCombination<float,4,float,float>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Multiply = cutlass::arch::OpMultiplyAdd;

template<bool ReduceA>
using Op = cutlass::gemm::device::GemmWithKReduction<H,Col,H,Row,float,Col,float,Math,ReduceA,Arch,
    Block,Warp,Inst,End,Grid,4,8,8,Multiply,cutlass::ComplexTransform::kNone,cutlass::ComplexTransform::kNone>;
int main() {
    static_assert(!std::is_same_v<typename Op<true>::GemmKernel,typename Op<false>::GemmKernel>);
}
