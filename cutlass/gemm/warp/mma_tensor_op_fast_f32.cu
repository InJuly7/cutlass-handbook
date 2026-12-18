/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_fast_f32",
  "learned": false,
  "title": "MmaTensorOpFastF32 · 使用 TF32 TensorOp 实现 FP32 warp 运算",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpFastF32": "使用 TF32 TensorOp 实现 FP32 warp 运算"
  },
  "knowledge_points": [
    "核对 fast FP32 构建器的实际类型与显式 warp 类实例化一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.op_multiply_add_fast_f32"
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
using MmaTensorOpFastF32=cutlass::gemm::warp::MmaTensorOpFastF32<
    Tile,float,Row,float,Col,float,Row,typename Built::Policy,1,false>;
int main() {
    static_assert(std::is_same_v<MmaTensorOpFastF32,Built>);
    static_assert(std::is_same_v<typename Built::ElementA,float>);
    static_assert(std::is_same_v<typename Built::ElementB,float>);
}
