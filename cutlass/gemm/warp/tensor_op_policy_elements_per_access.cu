/* demo-meta
{
  "id": "cutlass.gemm.warp.tensor_op_policy_elements_per_access",
  "learned": false,
  "title": "TensorOpPolicy::kElementsPerAccess · 读取 warp 尾处理的片段宽度",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TensorOpPolicy::kElementsPerAccess": "读取 TensorOp warp 尾处理策略规定的片段访问元素数"
  },
  "knowledge_points": [
    "对相同的 32×32 warp tile 和 16×8 MMA 指令 tile，核对行主序策略每次取两个累加元素，列主序策略每次取一个。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/gemm/gemm.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/epilogue/warp/tensor_op_policy.h>

int main() {
    using Warp = cutlass::gemm::GemmShape<32, 32, 32>;
    using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
    using TensorOpPolicy = cutlass::epilogue::warp::TensorOpPolicy<Warp, Instruction, cutlass::layout::RowMajor>;
    using ColumnPolicy = cutlass::epilogue::warp::TensorOpPolicy<Warp, Instruction, cutlass::layout::ColumnMajor>;
    static_assert(TensorOpPolicy::kElementsPerAccess == 2);
    static_assert(ColumnPolicy::kElementsPerAccess == 1);
}
