/* demo-meta
{
  "id": "cutlass.gemm.persistent_scheduler",
  "learned": false,
  "title": "PersistentScheduler · 选择 SM90 块调度器",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PersistentScheduler": "为 SM90 选择持续处理多个输出块的调度器."
  },
  "knowledge_points": [
    "默认 swizzle 上限为 1."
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
        cutlass::gemm::PersistentScheduler, cutlass::arch::Sm90,
        Shape<_128, _128, _64>, Shape<_1, _1, _1>>::Scheduler;
    Scheduler::Arguments args{};
    assert(args.max_swizzle_size == 1);
}
