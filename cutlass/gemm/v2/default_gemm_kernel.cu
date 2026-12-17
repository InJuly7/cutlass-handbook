/* demo-meta
{
  "id": "cutlass.gemm.v2.default_gemm_kernel",
  "learned": false,
  "title": "DefaultGemm · 从经典 GEMM 选择 Mma、epilogue 与 swizzle",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultGemm": "从经典 GEMM 选择 Mma、epilogue 与 swizzle"
  },
  "knowledge_points": [
    "构造 FP16 输入、FP32 累加的 SM80 GEMM 内核，核对 Mma 的 M/N/K 分块与配置一致。"
  ],
  "prerequisites": [
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cute.layout.shape",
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
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/gemm/device/gemm.h>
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
int main() {
    using Kernel = cutlass::gemm::kernel::DefaultGemm<H,Row,8,H,Col,8,float,Row,float,Math,Arch,Block,Warp,Inst,End,Grid,3,false,Multiply>::GemmKernel;
    static_assert(Kernel::Mma::Shape::kM==Block::kM);
    static_assert(Kernel::Mma::Shape::kN==Block::kN && Kernel::Mma::Shape::kK==Block::kK);
}
