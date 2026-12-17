/* demo-meta
{
  "id": "cutlass.gemm.requires_separate_reduction",
  "learned": false,
  "title": "requires_separate_reduction · 查询是否有单独的规约工作项",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "requires_separate_reduction": "查询是否有单独的规约工作项"
  },
  "knowledge_points": [
    "对比独立规约工作数为 0 与 3 的两份参数. 只有后者需要额外的规约工作."
  ],
  "prerequisites": [
    "cutlass.gemm.streamk_arguments",
    "cutlass.gemm.work_k_tile_count",
    "cutlass.gemm.scheduler_grid_shape"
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

int main() {
    Scheduler::Params params{};
    params.separate_reduction_units_ = 0;
    assert(!Scheduler::requires_separate_reduction(params));
    params.separate_reduction_units_ = 3;
    assert(Scheduler::requires_separate_reduction(params));
}
