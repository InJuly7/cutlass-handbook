/* demo-meta
{
  "id": "cutlass.gemm.v2.default_gemm_universal_kernel",
  "learned": false,
  "title": "DefaultGemmUniversal · 选择经典通用 GEMM 的内部 kernel",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultGemmUniversal": "选择经典通用 GEMM 的内部 kernel"
  },
  "knowledge_points": [
    "以不做共轭的 A、B 配置构造通用内核。核对主循环 K 分块和可实例化的公开 Arguments。"
  ],
  "prerequisites": [
    "cutlass.gemm.complex_transform",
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
#include <cutlass/gemm/kernel/default_gemm_universal.h>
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
    static_assert(Kernel::Mma::Shape::kK==Block::kK);
    static_assert(sizeof(typename Kernel::Arguments)>0);
}
