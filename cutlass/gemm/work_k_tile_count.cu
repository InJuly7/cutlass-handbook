/* demo-meta
{
  "id": "cutlass.gemm.work_k_tile_count",
  "learned": false,
  "title": "get_work_k_tile_count · 读取当前工作项负责的 K tile 数",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "get_work_k_tile_count": "普通持久调度按问题 K 和 tile K 计算完整范围。Stream-K 从工作项取得分段长度。"
  },
  "knowledge_points": [
    "K 长度 160、tile 长度 64 时完整范围是 3 个 tile，另一个 Stream-K 工作项只负责 2 个。"
  ],
  "prerequisites": [
    "cutlass.gemm.work_tile_info",
    "cutlass.gemm.decomposition_mode"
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
    const auto problem = cute::make_shape(128, 128, 160, 1);

    const Full::WorkTileInfo full{0, 0, 0, true};
    Partitioned::WorkTileInfo partial{};
    partial.k_tile_count = 2;
    assert(Full::get_work_k_tile_count(full, problem, Tile{}) == 3);
    assert(Partitioned::get_work_k_tile_count(partial, problem, Tile{}) == 2);
}
