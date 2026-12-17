/* demo-meta
{
  "id": "cutlass.gemm.work_k_tile_start",
  "learned": false,
  "title": "get_work_k_tile_start · 定位工作项的首个 K tile",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "get_work_k_tile_start": "普通持久调度从 K tile 0 开始。Stream-K 从工作项的 K_idx 取得分段起点。"
  },
  "knowledge_points": [
    "用 Stream-K 的 K_idx 为 3 验证分段起点，同时核对常规路径起点为 0。"
  ],
  "prerequisites": [
    "cutlass.gemm.work_k_tile_count"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

int main() {
    using Tile = cute::Shape<cute::_128, cute::_128, cute::_64>;
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using Full = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90;
    using Partitioned = cutlass::gemm::kernel::detail::TileSchedulerSelector<
        cutlass::gemm::StreamKScheduler, cutlass::arch::Sm90, Tile, Cluster>::Scheduler;

    const Full::WorkTileInfo full{0, 0, 0, true};
    Partitioned::WorkTileInfo partial{};
    partial.K_idx = 3;
    partial.k_tile_count = 2;
    assert(Full::get_work_k_tile_start(full) == 0);
    assert(Partitioned::get_work_k_tile_start(partial) == 3);
}
