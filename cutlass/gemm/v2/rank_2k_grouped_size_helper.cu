/* demo-meta
{
  "id": "cutlass.gemm.v2.rank_2k_grouped_size_helper",
  "learned": false,
  "title": "Rank2KGroupedProblemSizeHelper · 统计含三角宏 tile 和补齐位置的工作量",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Rank2KGroupedProblemSizeHelper": "统计含三角宏 tile 和补齐位置的工作量"
  },
  "knowledge_points": [
    "128×128 输出对应 2×4 tile 网格，分派 6 个三角实际 tile。132×132 输出对应 3×5 网格，补齐后分派 12 个位置。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.rank_2k_grouped_offset_helper"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/rank_2k_grouped_problem_visitor.h>

using Tile = cutlass::gemm::GemmShape<64, 32, 8>;

int main() {
    using Geometry = cutlass::gemm::kernel::detail::Rank2KGroupedProblemSizeHelper<Tile>;
    auto aligned = Geometry::grid_shape({128, 128, 8});
    assert(aligned.m() == 2 && aligned.n() == 4 && Geometry::tile_count(aligned) == 6);
    auto fringe = Geometry::grid_shape({132, 132, 8});
    assert(fringe.m() == 3 && fringe.n() == 5 && Geometry::tile_count(fringe) == 12);
}
