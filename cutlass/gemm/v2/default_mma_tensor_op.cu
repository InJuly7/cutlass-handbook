/* demo-meta
{
  "id": "cutlass.gemm.v2.default_mma_tensor_op",
  "learned": false,
  "title": "DefaultMmaTensorOp · 从指令 tile 选择整 warp 的 MMA 类型",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultMmaTensorOp": "从指令 tile 选择整 warp 的 MMA 类型"
  },
  "knowledge_points": [
    "把 FP16 的 16×8×16 指令映射到 32×32×16 的 warp tile，核对 C 累加片段元素数。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cute.layout.shape",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/gemm/warp/default_mma_tensor_op.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using WarpTile = cutlass::gemm::GemmShape<32, 32, 16>;
    using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
    using Half = cutlass::half_t;
    using WarpMma = cutlass::gemm::warp::DefaultMmaTensorOp<
        WarpTile, Instruction, Half, Row, Half, Col, float, Row>::Type;
    static_assert(WarpMma::Shape::kM == 32 && WarpMma::Shape::kN == 32);
    static_assert(WarpMma::FragmentC::kElements == 32);
}
