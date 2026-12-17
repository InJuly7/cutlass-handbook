/* demo-meta
{
  "id": "cutlass.gemm.scheduler_clc_response",
  "learned": false,
  "title": "CLCResponse · 读取动态调度响应的字节数",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "CLCResponse": "读取动态调度响应的字节数"
  },
  "knowledge_points": [
    "对比 SM100 动态持久调度器的 16 字节响应与 Hopper Stream-K 的占位类型."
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
    using Response = typename Blackwell::CLCResponse;
    static_assert(sizeof(Response) == 16);
    static_assert(std::is_empty_v<typename Scheduler::CLCResponse>);
}
