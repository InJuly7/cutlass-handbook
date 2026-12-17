/* demo-meta
{
  "id": "cutlass.gemm.v2.grouped_problem_size_helper",
  "learned": false,
  "title": "GemmGroupedProblemSizeHelper · 把分组 GEMM 的问题坐标换算成 tile 数",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmGroupedProblemSizeHelper": "把分组 GEMM 的问题坐标换算成 tile 数"
  },
  "knowledge_points": [
    "用非方形 tile 验证向上取整。打开转置选项后交换 M、N，保留 K 并得到不同的 tile 数。"
  ],
  "prerequisites": [
    "cutlass.layout.gemm_coord",
    "cutlass.gemm.gemm_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/gemm_grouped_problem_visitor.h>

int main() {
    using Tile = cutlass::gemm::GemmShape<32, 64, 8>;
    using Normal = cutlass::gemm::kernel::detail::GemmGroupedProblemSizeHelper<Tile, false>;
    using Transposed = cutlass::gemm::kernel::detail::GemmGroupedProblemSizeHelper<Tile, true>;
    cutlass::gemm::GemmCoord problem(97, 65, 9);
    Normal::possibly_transpose_problem(problem);
    auto normal = Normal::grid_shape(problem);
    assert(normal.m() == 4 && normal.n() == 2 && Normal::tile_count(normal) == 8);
    Transposed::possibly_transpose_problem(problem);
    auto transposed = Transposed::grid_shape(problem);
    assert(problem.m() == 65 && problem.n() == 97 && problem.k() == 9);
    assert(transposed.m() == 3 && transposed.n() == 2 && Transposed::tile_count(transposed) == 6);
}
