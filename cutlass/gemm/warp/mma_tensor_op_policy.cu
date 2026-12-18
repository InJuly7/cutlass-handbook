/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_policy",
  "learned": false,
  "title": "MmaTensorOp::Policy · 取得 TensorOp warp 指令策略",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOp::Policy": "取得 TensorOp warp 指令策略"
  },
  "knowledge_points": [
    "对 FP64 8×8×4 指令，核对 warp 公开策略的 Operator 与底层指令类型一致，并用 OpDelta 检查相邻指令间距。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_tensor_op"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/default_mma_tensor_op.h>
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = cutlass::gemm::GemmShape<32,32,4>;
using Inst = cutlass::gemm::GemmShape<8,8,4>;
using MmaTensorOp = cutlass::gemm::warp::DefaultMmaTensorOp<
    Tile,Inst,double,Row,double,Col,double,Row>::Type;

int main() {
    using Plan = typename MmaTensorOp::Policy;
    static_assert(std::is_same_v<typename Plan::Operator, typename MmaTensorOp::ArchMmaOperator>);
    static_assert(std::is_same_v<typename Plan::Operator::Shape, Inst>);
    static_assert(Plan::OpDelta::kRow == 1 && Plan::OpDelta::kColumn == 1);
}
