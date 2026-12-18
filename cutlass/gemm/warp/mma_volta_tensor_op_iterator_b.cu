/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_volta_tensor_op_iterator_b",
  "learned": false,
  "title": "MmaVoltaTensorOp::IteratorB · 取得 Volta warp 的 B 乘数迭代器",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaVoltaTensorOp::IteratorB": "从 Volta warp 乘加类型取得 B 共享内存乘数迭代器。"
  },
  "knowledge_points": [
    "SM70 的 32×32×32 warp tile 使用 FP16 B 迭代器，片段类型和 warp 的 FragmentB 一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.mma_pipelined_policy",
    "cutlass.arch.sm70_arch_tag",
    "cutlass.gemm.warp.mma_volta_tensor_op_multiplicand_tile_iterator"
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
    using Input = typename MmaVoltaTensorOp::IteratorB;
    static_assert(std::is_same_v<typename Input::Element, H>);
    static_assert(std::is_same_v<typename Input::Fragment, typename MmaVoltaTensorOp::FragmentB>);
    static_assert(Input::kThreads == 32);
}
