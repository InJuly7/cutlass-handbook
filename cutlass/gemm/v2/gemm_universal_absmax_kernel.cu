/* demo-meta
{
  "id": "cutlass.gemm.v2.gemm_universal_absmax_kernel",
  "learned": false,
  "title": "GemmUniversalWithAbsMax::GemmKernel · 读取设备包装器选定的内核",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversalWithAbsMax::GemmKernel": "公开设备包装器选择的内核类型."
  },
  "knowledge_points": [
    "验证带缩放和 amax 的设备包装器与其底层内核公开相同的参数类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.gemm_universal_absmax"
  ],
  "cuda_arch": "sm_89"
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
    using GemmUniversalWithAbsMax = cutlass::gemm::device::GemmUniversalWithAbsMax<
        F8,Row,F8,Col,F8,Row,float,Math,Arch,Block,Warp,Inst,Act,Grid,3,16,16,Multiply>;
    using Bound = GemmUniversalWithAbsMax::GemmKernel;
    static_assert(std::is_same_v<typename GemmUniversalWithAbsMax::Arguments, typename Bound::Arguments>);
}
