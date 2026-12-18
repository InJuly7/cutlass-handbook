/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt_tile_iterator_policy",
  "learned": false,
  "title": "MmaSimtTileIterator::Policy · 从 SIMT 累加器迭代器取得 lane 策略",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaSimtTileIterator::Policy": "从 SIMT 累加器迭代器取得 lane 策略"
  },
  "knowledge_points": [
    "核对 C 迭代器保存构造时传入的 4×8 线程布局和 4×4 lane 分块。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_simt_tile_iterator_fragment"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/mma_simt.h>
int main() {
    using Row = cutlass::layout::RowMajor;
    using ThreadPlan = cutlass::gemm::warp::MmaSimtPolicy<
        cutlass::MatrixShape<4,8>, cutlass::layout::RowMajorInterleaved<2>, cutlass::gemm::GemmShape<4,4,1>>;
    using MmaSimtTileIterator = cutlass::gemm::warp::MmaSimtTileIterator<
        cutlass::MatrixShape<16,32>, cutlass::gemm::Operand::kC, float, Row, ThreadPlan>;
    using Plan = typename MmaSimtTileIterator::Policy;
    static_assert(std::is_same_v<Plan, ThreadPlan>);
    static_assert(Plan::WarpShape::kRow == 4 && Plan::WarpShape::kColumn == 8);
}
