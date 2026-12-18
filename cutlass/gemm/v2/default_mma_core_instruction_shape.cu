/* demo-meta
{
  "id": "cutlass.gemm.v2.default_mma_core_instruction_shape",
  "learned": false,
  "title": "DefaultMmaCore::InstructionShape · 读取经典主循环配置的单条乘加指令的 MNK 分块",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultMmaCore::InstructionShape": "读取经典主循环配置的单条乘加指令的 MNK 分块"
  },
  "knowledge_points": [
    "核对普通行列主序与 32 元素交错的 SM75、SM80 整数矩阵乘配置，公开形状等于实例化传入的类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_core",
    "cutlass.layout.columnmajorinterleaved",
    "cutlass.layout.rowmajorinterleaved",
    "cutlass.gemm.op_saturate"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/threadblock/default_mma_core_sm80.h>
#include <cutlass/gemm/threadblock/default_mma_core_sm75.h>
namespace G=cutlass::gemm;
using Row=cutlass::layout::RowMajor;
using Col=cutlass::layout::ColumnMajor;
using C32=cutlass::layout::ColumnMajorInterleaved<32>;
using R32=cutlass::layout::RowMajorInterleaved<32>;
using Block=G::GemmShape<128,64,64>;
using Warp=G::GemmShape<64,64,64>;
using Inst=G::GemmShape<16,8,32>;
using Block75=G::GemmShape<64,64,64>;
using Warp75=G::GemmShape<32,32,64>;
using Inst75=G::GemmShape<8,8,16>;
using Math=cutlass::arch::OpClassTensorOp;
using Op=cutlass::arch::OpMultiplyAddSaturate;
using DefaultMmaCore=G::threadblock::DefaultMmaCore<
    Block,Warp,Inst,int8_t,Row,int8_t,Col,int32_t,Row,Math,3,Op>;
using Interleaved80=G::threadblock::DefaultMmaCore<
    Block,Warp,Inst,int8_t,C32,int8_t,R32,int32_t,C32,Math,3,Op,true>;
using Interleaved75=G::threadblock::DefaultMmaCore<
    Block75,Warp75,Inst75,int8_t,C32,int8_t,R32,int32_t,C32,Math,2,Op,true>;
int main() {
    static_assert(std::is_same_v<typename DefaultMmaCore::InstructionShape,Inst>);
    static_assert(std::is_same_v<typename Interleaved80::InstructionShape,Inst>);
    static_assert(std::is_same_v<typename Interleaved75::InstructionShape,Inst75>);
}
