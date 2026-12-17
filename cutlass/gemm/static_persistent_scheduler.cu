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
    "核对 SM100 显式静态与默认持久标签的动态标志，以及 SM90 和 SM100 静态类型的差异。"
  ],
  "prerequisites": [
    "cutlass.gemm.persistent_scheduler",
    "cutlass.gemm.scheduler_is_dynamic",
    "cutlass.gemm.sm100"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

using Tile = cute::Shape<cute::_128, cute::_128, cute::_64>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
using StaticBlackwell = cutlass::gemm::kernel::detail::TileSchedulerSelector<
    cutlass::gemm::StaticPersistentScheduler, cutlass::arch::Sm100, Tile, Cluster>::Scheduler;
using DefaultBlackwell = cutlass::gemm::kernel::detail::TileSchedulerSelector<
    cutlass::gemm::PersistentScheduler, cutlass::arch::Sm100, Tile, Cluster>::Scheduler;
using StaticHopper = cutlass::gemm::kernel::detail::TileSchedulerSelector<
    cutlass::gemm::StaticPersistentScheduler, cutlass::arch::Sm90, Tile, Cluster>::Scheduler;

int main() {
    static_assert(!StaticBlackwell::IsDynamicPersistent);
    static_assert(DefaultBlackwell::IsDynamicPersistent);
    static_assert(!StaticHopper::IsDynamicPersistent);
    static_assert(!std::is_same_v<StaticBlackwell, StaticHopper>);
}
