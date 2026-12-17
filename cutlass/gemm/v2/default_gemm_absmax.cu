/* demo-meta
{
  "id": "cutlass.gemm.v2.default_gemm_absmax",
  "learned": false,
  "title": "DefaultGemmWithAbsMax · 从 FP8 GEMM 生成带 amax 的内核",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultGemmWithAbsMax": "从 FP8 GEMM 生成带 amax 的内核"
  },
  "knowledge_points": [
    "为 Ada FP8 GEMM 实例化缩放和绝对最大值尾处理，验证内部 Arguments 类型可用。"
  ],
  "prerequisites": [
    "cutlass.gemm.complex_transform",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.v2.linear_scaling_absmax",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.epilogue.relu",
    "cutlass.arch.sm89_arch_tag",
    "cute.arch.float_e4m3"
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
#include <cutlass/gemm/kernel/default_gemm_with_absmax.h>
#include <cutlass/gemm/device/gemm_universal_with_absmax.h>
#include <cutlass/epilogue/thread/linear_combination_generic_with_scaling.h>

using F8 = cutlass::float_e4m3_t;
using Act = cutlass::epilogue::thread::LinearCombinationGenericWithScalingAndAbsMax<
    cutlass::epilogue::thread::ReLu,F8,F8,8,float,float>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm89;
using Math = cutlass::arch::OpClassTensorOp;
using Block = cutlass::gemm::GemmShape<128,64,128>;
using Warp = cutlass::gemm::GemmShape<64,32,128>;
using Inst = cutlass::gemm::GemmShape<16,8,32>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Multiply = cutlass::arch::OpMultiplyAdd;
int main() {
    using Op = cutlass::gemm::kernel::DefaultGemmWithAbsMax<
        F8,Row,cutlass::ComplexTransform::kNone,16,F8,Col,cutlass::ComplexTransform::kNone,16,
        F8,Row,float,Math,Arch,Block,Warp,Inst,Act,Grid,3,Multiply>;
    static_assert(sizeof(typename Op::GemmKernel::Arguments)>0);
}
