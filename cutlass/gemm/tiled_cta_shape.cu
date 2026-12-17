/* demo-meta
{
  "id": "cutlass.gemm.tiled_cta_shape",
  "learned": false,
  "title": "get_tiled_cta_shape_mnl · 从问题形状得到逻辑 CTA 网格",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "get_tiled_cta_shape_mnl": "按 tile 对 M 和 N 向上取整，再补齐到 cluster 形状的倍数。L 保留批次数。"
  },
  "knowledge_points": [
    "核对 257 × 129 问题使用 128 × 64 tile 和 2 × 1 cluster 时得到 4 × 3 × 2。"
  ],
  "prerequisites": [
    "cutlass.gemm.persistent_scheduler",
    "cute.layout.shape"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

int main() {
    using Scheduler = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90;
    using Tile = cute::Shape<cute::_128, cute::_64, cute::_32>;
    using Cluster = cute::Shape<cute::_2, cute::_1, cute::_1>;
    const auto problem = cute::make_shape(257, 129, 64, 2);
    const auto grid = Scheduler::get_tiled_cta_shape_mnl(problem, Tile{}, Cluster{});
    assert(grid.x == 4 && grid.y == 3 && grid.z == 2);
}
