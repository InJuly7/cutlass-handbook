/* demo-meta
{
  "id": "cutlass.gemm.v2.rank_2k_epilogue_output_op",
  "learned": false,
  "title": "Rank2K::EpilogueOutputOp · 读取对称秩 2K 更新的输出算子",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Rank2K::EpilogueOutputOp": "读取对称秩 2K 更新的输出算子"
  },
  "knowledge_points": [
    "Rank2K 直接公开模板传入的 FP64 线性组合。用 Params 绑定 alpha 和 beta，并检查两者的值。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.rank_2k",
    "cutlass.gemm.linear_combination"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/rank_2k.h>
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
using Rank2K = cutlass::gemm::device::Rank2K<
    double,Col,double,Col,double,Col,cutlass::FillMode::kLower,double,Math,Arch,Block,Warp,Inst,End,Grid,
    4,1,1,false,Multiply,cutlass::ComplexTransform::kNone,cutlass::ComplexTransform::kNone,cutlass::BlasMode::kSymmetric>;

int main() {
    using Output = Rank2K::EpilogueOutputOp;
    static_assert(std::is_same_v<Output, End>);
    Output::Params coefficients(2.0, -0.5);
    assert(coefficients.alpha == 2.0 && coefficients.beta == -0.5);
}
