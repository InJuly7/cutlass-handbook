/* demo-meta
{
  "id": "cutlass.gemm.v2.rank_2k_grouped_device",
  "learned": false,
  "title": "Rank2KGrouped · 将 Rank2K 分组内核接到设备入口",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Rank2KGrouped": "将 Rank2K 分组内核接到设备入口"
  },
  "knowledge_points": [
    "将由设备计算分组任务的内核包装为设备接口，并核对参数类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.complex_transform",
    "cutlass.gemm.v2.default_rank_2k_grouped",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.group_schedule",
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
#include <cutlass/blas3_types.h>
#include <cutlass/gemm/kernel/rank_2k_grouped.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/rank_2k_grouped.h>
#include <cutlass/gemm/kernel/default_rank_2k_grouped.h>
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
using Kernel = typename cutlass::gemm::kernel::DefaultRank2KGrouped<
    double,Col,cutlass::ComplexTransform::kNone,1,double,Col,cutlass::ComplexTransform::kNone,1,
    double,Col,cutlass::FillMode::kLower,double,Math,Arch,Block,Warp,Inst,End,Grid,4,Multiply,
    cutlass::BlasMode::kSymmetric,cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::Rank2Kkernel;
int main() {
    using Op = cutlass::gemm::device::Rank2KGrouped<Kernel>;
    static_assert(std::is_same_v<typename Op::Arguments,typename Kernel::Arguments>);
}
