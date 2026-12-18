/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt_instruction_shape",
  "learned": false,
  "title": "MmaSimt::InstructionShape · 读取 warp 乘加或累加迭代器的指令形状",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaSimt::InstructionShape": "读取 warp 乘加或累加迭代器的指令形状"
  },
  "knowledge_points": [
    "核对公开指令形状与构造的指令 tile 一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_simt_policy_member"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/mma_simt.h>
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = cutlass::gemm::GemmShape<16,32,8>;
using ThreadPlan = cutlass::gemm::warp::MmaSimtPolicy<
    cutlass::MatrixShape<4,8>,cutlass::layout::RowMajorInterleaved<2>,cutlass::gemm::GemmShape<4,4,1>>;
using MmaSimt = cutlass::gemm::warp::MmaSimt<Tile,float,Row,float,Col,float,Row,ThreadPlan>;

int main() {
    static_assert(std::is_same_v<typename MmaSimt::InstructionShape,cutlass::gemm::GemmShape<1,1,1>>);
}
