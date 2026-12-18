/* demo-meta
{
  "id": "cutlass.gemm.static_persistent_scheduler",
  "learned": false,
  "title": "StaticPersistentScheduler · 显式请求静态持久调度",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "StaticPersistentScheduler": "用调度标签请求静态持久调度，实际调度类型由目标架构选择。"
  },
  "knowledge_points": [
    "Hopper 显式静态持久调度和默认持久调度标签选择同一个静态调度器。"
  ],
  "prerequisites": [
    "cutlass.gemm.persistent_scheduler",
    "cutlass.gemm.sm90",
    "cutlass.gemm.streamk_arguments",
    "cutlass.gemm.work_k_tile_count",
    "cutlass.gemm.scheduler_grid_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

using Tile = cute::Shape<cute::_128, cute::_128, cute::_64>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
using DefaultHopper = cutlass::gemm::kernel::detail::TileSchedulerSelector<
    cutlass::gemm::PersistentScheduler, cutlass::arch::Sm90, Tile, Cluster>::Scheduler;
using StaticHopper = cutlass::gemm::kernel::detail::TileSchedulerSelector<
    cutlass::gemm::StaticPersistentScheduler, cutlass::arch::Sm90, Tile, Cluster>::Scheduler;

int main() {
    static_assert(std::is_same_v<StaticHopper, DefaultHopper>);
}
