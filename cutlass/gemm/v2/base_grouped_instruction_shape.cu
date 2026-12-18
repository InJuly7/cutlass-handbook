/* demo-meta
{
  "id": "cutlass.gemm.v2.base_grouped_instruction_shape",
  "learned": false,
  "title": "BaseGrouped::InstructionShape · 读取分组设备包装器的单条乘加指令的 MNK 分块",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "BaseGrouped::InstructionShape": "读取分组设备包装器的单条乘加指令的 MNK 分块"
  },
  "knowledge_points": [
    "核对 FP16 GemmGrouped 与 FP64 Rank2KGrouped 均从 kernel 转发相应的形状。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.base_grouped_threadblock_shape"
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
#include <cutlass/blas3_types.h>
#include <cutlass/gemm/kernel/rank_2k_grouped.h>
#include <cutlass/gemm/device/rank_2k_grouped.h>
#include <cutlass/gemm/kernel/default_rank_2k_grouped.h>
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
    using BaseGrouped = cutlass::gemm::device::BaseGrouped<Kernel>;
    using Grouped = cutlass::gemm::device::GemmGrouped<Kernel>;
    static_assert(std::is_same_v<typename BaseGrouped::InstructionShape, Inst>);
    static_assert(std::is_same_v<typename Grouped::InstructionShape, typename BaseGrouped::InstructionShape>);

    using RankBlock = cutlass::gemm::GemmShape<64,64,16>;
    using RankWarp = cutlass::gemm::GemmShape<32,32,16>;
    using RankInst = cutlass::gemm::GemmShape<8,8,4>;
    using RankEnd = cutlass::epilogue::thread::LinearCombination<double,1,double,double>;
    using RankKernel = typename cutlass::gemm::kernel::DefaultRank2KGrouped<
        double,Col,cutlass::ComplexTransform::kNone,1,double,Col,cutlass::ComplexTransform::kNone,1,
        double,Col,cutlass::FillMode::kLower,double,Math,Arch,RankBlock,RankWarp,RankInst,RankEnd,
        Grid,4,Multiply,cutlass::BlasMode::kSymmetric,cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::Rank2Kkernel;
    using RankBase = cutlass::gemm::device::BaseGrouped<RankKernel>;
    using Rank = cutlass::gemm::device::Rank2KGrouped<RankKernel>;
    static_assert(std::is_same_v<typename Rank::InstructionShape, typename RankBase::InstructionShape>);
    static_assert(std::is_same_v<typename Rank::InstructionShape, RankInst>);
}
