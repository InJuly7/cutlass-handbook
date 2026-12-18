/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_volta_tensor_op_instruction_shape",
  "learned": false,
  "title": "MmaVoltaTensorOp::InstructionShape · 读取 warp 乘加或累加迭代器的指令形状",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaVoltaTensorOp::InstructionShape": "读取 warp 乘加或累加迭代器的指令形状"
  },
  "knowledge_points": [
    "Volta 架构配置输入 8×8×4，warp 运算的 InstructionShape 公开内部组合指令 16×16×4。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_volta_tensor_op_policy"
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
    static_assert(std::is_same_v<typename MmaVoltaTensorOp::InstructionShape,cutlass::gemm::GemmShape<16,16,4>>);
}
