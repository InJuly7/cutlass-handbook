/* demo-meta
{
  "id": "cutlass.gemm.v2.gemm_universal_base",
  "learned": false,
  "title": "GemmUniversalBase · 为经典 GEMM 内核建立设备封装",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversalBase": "为经典 GEMM 内核建立设备封装"
  },
  "knowledge_points": [
    "将 DefaultGemmUniversal 生成的内核传给设备层 Base，检查公开内核和参数与原始内核一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.complex_transform",
    "cutlass.gemm.v2.default_gemm_universal_kernel",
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
#include <cutlass/gemm/device/gemm_universal_base.h>
#include <cutlass/gemm/device/gemm_universal.h>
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
using Kernel = cutlass::gemm::kernel::DefaultGemmUniversal<
    H,Row,cutlass::ComplexTransform::kNone,8,
    H,Col,cutlass::ComplexTransform::kNone,8,float,Row,float,
    Math,Arch,Block,Warp,Inst,End,Grid,3,Multiply>::GemmKernel;
int main() {
    using Base = cutlass::gemm::device::GemmUniversalBase<Kernel>;
    static_assert(std::is_same_v<typename Base::GemmKernel,Kernel>);
    static_assert(std::is_same_v<typename Base::Arguments,typename Kernel::Arguments>);
}
