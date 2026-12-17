/* demo-meta
{
  "id": "cutlass.gemm.grouped_tiled_cta_shape",
  "learned": false,
  "title": "GroupParams::get_tiled_cta_shape_mnl · 把分组 CTA 计数转换为逻辑网格",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "GroupParams::get_tiled_cta_shape_mnl": "接收分组调度已算好的 M、N 方向 CTA 计数，返回单批次逻辑网格。"
  },
  "knowledge_points": [
    "单 CTA cluster 时将预计算的 5 × 1 个工作单元表示成 5 × 1 × 1。"
  ],
  "prerequisites": [
    "cutlass.gemm.tiled_cta_shape",
    "cutlass.gemm.group_problem_shape",
    "cutlass.layout.gemm_coord",
    "cutlass.gemm.sm90_group_scheduler_params"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

int main() {
    using Shape = cute::Shape<int, int, int>;
    using Group = cutlass::gemm::GroupProblemShape<Shape>;
    using GroupParams = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90GroupParams<Group>;
    const cutlass::gemm::GemmCoord cluster(1, 1, 1);
    const auto grid = GroupParams::get_tiled_cta_shape_mnl(cluster, 5, 1);
    assert(grid.x == 5 && grid.y == 1 && grid.z == 1);
}
