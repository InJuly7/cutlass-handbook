/* demo-meta
{
  "id": "cutlass.gemm.v2.base_grouped_gemm",
  "learned": false,
  "title": "BaseGrouped · 用 BaseGrouped 包装有分组调度的 GEMM",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "BaseGrouped": "用 BaseGrouped 包装有分组调度的 GEMM"
  },
  "knowledge_points": [
    "按公开 kernel 类型构造设备封装，核对 BaseGrouped 保留底层的 Arguments 类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.complex_transform",
    "cutlass.gemm.default_gemm_grouped",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.group_schedule",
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
#include <cutlass/gemm/device/base_grouped.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/gemm/device/gemm_grouped.h>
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
    using Build = cutlass::gemm::kernel::DefaultGemmGrouped<
        H,Row,cutlass::ComplexTransform::kNone,8,H,Col,cutlass::ComplexTransform::kNone,8,
        float,Row,float,Math,Arch,Block,Warp,Inst,End,Grid,3,
        cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly,Multiply>;
    using Kernel = typename Build::GemmKernel;
    using Op = cutlass::gemm::device::BaseGrouped<Kernel>;
    static_assert(std::is_same_v<typename Op::Arguments,typename Kernel::Arguments>);
}
