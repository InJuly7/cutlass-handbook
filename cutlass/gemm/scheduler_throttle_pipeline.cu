/* demo-meta
{
  "id": "cutlass.gemm.scheduler_throttle_pipeline",
  "learned": false,
  "title": "ThrottlePipeline · 读取调度背压对应的流水线类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ThrottlePipeline": "读取调度背压对应的流水线类型"
  },
  "knowledge_points": [
    "对比 Hopper Stream-K 的零槽占位类型与 SM100 动态调度的两槽异步背压流水线."
  ],
  "prerequisites": [
    "cutlass.gemm.streamk_arguments",
    "cutlass.gemm.work_k_tile_count",
    "cutlass.gemm.scheduler_grid_shape",
    "cutlass.gemm.sm100_scheduler_grid_shape",
    "cutlass.pipeline.pipeline_empty",
    "cutlass.pipeline.pipeline_async"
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
    using Static = typename Scheduler::ThrottlePipeline;
    using Dynamic = typename Blackwell::ThrottlePipeline;
    static_assert(std::is_same_v<Static, cutlass::PipelineEmpty>);
    static_assert(std::is_same_v<Dynamic, cutlass::PipelineAsync<2>>);
}
