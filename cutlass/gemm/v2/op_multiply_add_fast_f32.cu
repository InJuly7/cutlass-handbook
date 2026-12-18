/* demo-meta
{
  "id": "cutlass.gemm.v2.op_multiply_add_fast_f32",
  "learned": false,
  "title": "OpMultiplyAddFastF32 · 选择 TF32 组合实现 FP32 TensorOp 乘加",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OpMultiplyAddFastF32": "选择 TF32 组合实现 FP32 TensorOp 乘加"
  },
  "knowledge_points": [
    "用 FP32 操作数构造 warp 运算，确认数学运算标签与 fast FP32 一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_tensor_op"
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
    static_assert(std::is_same_v<typename Built::MathOperator,cutlass::arch::OpMultiplyAddFastF32>);
}
