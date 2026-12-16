/* demo-meta
{
  "id": "cutlass.gemm.streamk_scheduler",
  "learned": false,
  "title": "StreamKScheduler · 选择 SM90 块调度器",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "StreamKScheduler": "允许沿 K 拆分工作, 具体分解由调度参数决定."
  },
  "knowledge_points": [
    "默认 swizzle 上限为 1. 默认 splits 为 1, 仍可通过调度参数选择分解模式."
  ],
  "prerequisites": [
    "cutlass.gemm.sm90",
    "cute.layout.shape"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

using namespace cute;

int main() {
    using Scheduler = typename cutlass::gemm::kernel::detail::TileSchedulerSelector<
        cutlass::gemm::StreamKScheduler, cutlass::arch::Sm90,
        Shape<_128, _128, _64>, Shape<_1, _1, _1>>::Scheduler;
    Scheduler::Arguments args{};
    assert(args.max_swizzle_size == 1);
    assert(args.splits == 1);
}
