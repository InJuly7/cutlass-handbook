/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_fast_f32_instruction_shape",
  "learned": false,
  "title": "MmaTensorOpFastF32::InstructionShape · 读取 fast FP32 warp 的内部 TF32 指令分块",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpFastF32::InstructionShape": "读取 fast FP32 warp 的内部 TF32 指令分块"
  },
  "knowledge_points": [
    "核对 FP32 输入使用 16×8×8 TF32 指令，公开类型与硬件运算一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_tensor_op_fast_f32"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/warp/default_mma_tensor_op.h>
#include <cutlass/gemm/warp/default_mma_tensor_op_sm80.h>
using Row=cutlass::layout::RowMajor;
using Col=cutlass::layout::ColumnMajor;
using Tile=cutlass::gemm::GemmShape<32,32,32>;
using Instruction=cutlass::gemm::GemmShape<16,8,8>;
using Built=cutlass::gemm::warp::DefaultMmaTensorOp<
    Tile,Instruction,float,Row,float,Col,float,Row,cutlass::arch::OpMultiplyAddFastF32>::Type;
int main() {
    using MmaTensorOpFastF32=Built;
    static_assert(std::is_same_v<typename MmaTensorOpFastF32::InstructionShape,Instruction>);
}
