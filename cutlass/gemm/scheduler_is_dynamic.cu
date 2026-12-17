/* demo-meta
{
  "id": "cutlass.gemm.scheduler_is_dynamic",
  "learned": false,
  "title": "IsDynamicPersistent · 区分静态与动态持久调度器",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "IsDynamicPersistent": "区分静态与动态持久调度器"
  },
  "knowledge_points": [
    "用类型的编译期标志区分 Hopper Stream-K 网格跨步和 SM100 CLC 动态分派."
  ],
  "prerequisites": [
    "cutlass.gemm.streamk_arguments",
    "cutlass.gemm.work_k_tile_count",
    "cutlass.gemm.scheduler_grid_shape",
    "cutlass.gemm.sm100_scheduler_grid_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

using Tile = cute::Shape<cute::_128, cute::_128, cute::_64>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
using Scheduler = cutlass::gemm::kernel::detail::TileSchedulerSelector<
    cutlass::gemm::StreamKScheduler, cutlass::arch::Sm90, Tile, Cluster>::Scheduler;

#include <type_traits>

using Blackwell = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm100<Cluster, 2>;

int main() {
    static_assert(!Scheduler::IsDynamicPersistent);
    static_assert(Blackwell::IsDynamicPersistent);
}
