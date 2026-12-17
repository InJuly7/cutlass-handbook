/* demo-meta
{
  "id": "cutlass.gemm.v2.rank_2k_grouped_epilogue_output_op",
  "learned": false,
  "title": "Rank2KGrouped::EpilogueOutputOp · 读取对称秩 2K 更新的输出算子",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Rank2KGrouped::EpilogueOutputOp": "读取对称秩 2K 更新的输出算子"
  },
  "knowledge_points": [
    "Rank2KGrouped 经 BaseGrouped 转发内核的尾处理算子。核对它与配置中指定的 FP64 线性组合一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.rank_2k_grouped_device",
    "cutlass.gemm.linear_combination"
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
using Rank2KGrouped = cutlass::gemm::device::Rank2KGrouped<Kernel>;

int main() {
    using Output = Rank2KGrouped::EpilogueOutputOp;
    static_assert(std::is_same_v<Output, End>);
}
