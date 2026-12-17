/* demo-meta
{
  "id": "cutlass.gemm.v2.gemm_universal_absmax",
  "learned": false,
  "title": "GemmUniversalWithAbsMax · 暴露带 FP8 缩放与 amax 参数的设备接口",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversalWithAbsMax": "暴露带 FP8 缩放与 amax 参数的设备接口"
  },
  "knowledge_points": [
    "构造 Ada FP8 通用 GEMM，检查设备层保留与内部 kernel 相同的参数类型。"
  ],
  "prerequisites": [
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
    using Op = cutlass::gemm::device::GemmUniversalWithAbsMax<
        F8,Row,F8,Col,F8,Row,float,Math,Arch,Block,Warp,Inst,Act,Grid,3,16,16,Multiply>;
    static_assert(std::is_same_v<typename Op::Arguments,typename Op::GemmKernel::Arguments>);
}
