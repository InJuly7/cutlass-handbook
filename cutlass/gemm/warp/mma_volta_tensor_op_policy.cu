/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_volta_tensor_op_policy",
  "learned": false,
  "title": "MmaVoltaTensorOp::Policy · 取得 Volta warp 的指令策略",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaVoltaTensorOp::Policy": "从 Volta warp 乘加类型读取底层指令策略。"
  },
  "knowledge_points": [
    "SM70 使用 FP16 8×8×4 指令，将 warp 公开的 Policy 与其 ArchMmaOperator 对照并核对 OpDelta。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_volta_tensor_op_iterator_b"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma.h>
using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<64,64,32>;
using Warp = cutlass::gemm::GemmShape<32,32,32>;
using Inst = cutlass::gemm::GemmShape<8,8,4>;
using Config = cutlass::gemm::threadblock::DefaultMma<
    H,Row,8,H,Col,8,float,Row,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm70,
    Block,Warp,Inst,2,cutlass::arch::OpMultiplyAdd>;

int main() {
    using MmaVoltaTensorOp = typename Config::MmaCore::MmaPolicy::Operator;
    using Plan = typename MmaVoltaTensorOp::Policy;
    static_assert(std::is_same_v<typename Plan::Operator, typename MmaVoltaTensorOp::ArchMmaOperator>);
    static_assert(Plan::OpDelta::kRow == 1 && Plan::OpDelta::kColumn == 1);
}
