/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_instruction_shape",
  "learned": false,
  "title": "MmaTensorOp::InstructionShape · 读取 warp 乘加或累加迭代器的指令形状",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOp::InstructionShape": "读取 warp 乘加或累加迭代器的指令形状"
  },
  "knowledge_points": [
    "核对公开指令形状与构造的指令 tile 一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_tensor_op_policy"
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
    static_assert(std::is_same_v<typename MmaTensorOp::InstructionShape,Inst>);
}
