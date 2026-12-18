/* demo-meta
{
  "id": "cutlass.gemm.dynamic_persistent_scheduler",
  "learned": false,
  "title": "DynamicPersistentScheduler · 显式选择动态持久调度",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DynamicPersistentScheduler": "用动态持久调度标签选择按设备工作队列动态领取 tile 的调度类型。"
  },
  "knowledge_points": [
    "对 SM100 的同一 tile 和 cluster，核对显式动态标签与默认 PersistentScheduler 选择相同类型，并与静态标签区分。"
  ],
  "prerequisites": [
    "cutlass.gemm.static_persistent_scheduler"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

using Tile = cute::Shape<cute::_128, cute::_128, cute::_64>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
template<class Tag>
using Scheduler = typename cutlass::gemm::kernel::detail::TileSchedulerSelector<
    Tag, cutlass::arch::Sm100, Tile, Cluster>::Scheduler;

int main() {
    using Dynamic = Scheduler<cutlass::gemm::DynamicPersistentScheduler>;
    using Default = Scheduler<cutlass::gemm::PersistentScheduler>;
    using Static = Scheduler<cutlass::gemm::StaticPersistentScheduler>;
    static_assert(std::is_same_v<Dynamic, Default>);
    static_assert(Dynamic::IsDynamicPersistent && !Static::IsDynamicPersistent);
}
