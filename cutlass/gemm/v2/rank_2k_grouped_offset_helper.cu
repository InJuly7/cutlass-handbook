/* demo-meta
{
  "id": "cutlass.gemm.v2.rank_2k_grouped_offset_helper",
  "learned": false,
  "title": "Rank2KGroupedProblemVisitorOffsetHelper · 把 SYR2K 的三角宏 tile 拆成两个实际列 tile",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Rank2KGroupedProblemVisitorOffsetHelper": "把 SYR2K 的三角宏 tile 拆成两个实际列 tile"
  },
  "knowledge_points": [
    "使用 64×32 的 CTA tile，验证每个宏 tile 在列方向对应两个 tile，行坐标保持不变。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/rank_2k_grouped_problem_visitor.h>

using Tile = cutlass::gemm::GemmShape<64, 32, 8>;

int main() {
    using Offset = cutlass::gemm::kernel::detail::Rank2KGroupedProblemVisitorOffsetHelper<Tile>;
    static_assert(Offset::kThreadblockSkewRatio == 2);
    assert(Offset::min_dim({3, 5, 1}) == 3);
    assert(Offset::macro_row_to_row(2, 5) == 2);
    assert(Offset::macro_col_to_col(2, 4) == 4);
    assert(Offset::macro_col_to_col(2, 5) == 5);
}
