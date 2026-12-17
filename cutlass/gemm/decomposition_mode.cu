/* demo-meta
{
  "id": "cutlass.gemm.decomposition_mode",
  "learned": false,
  "title": "DecompositionMode · 选择 Stream-K 调度的分解方式",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "DecompositionMode": "调度参数可选择由启发式决定、按输出 tile 分派、固定 Split-K 或按工作量分派 Stream-K。"
  },
  "knowledge_points": [
    "核对默认选择以及三个显式模式能分别传入调度参数。"
  ],
  "prerequisites": [
    "cutlass.gemm.streamk_scheduler"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

int main() {
    using Tile = cute::Shape<cute::_128, cute::_128, cute::_64>;
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using Scheduler = typename cutlass::gemm::kernel::detail::TileSchedulerSelector<
        cutlass::gemm::StreamKScheduler, cutlass::arch::Sm90, Tile, Cluster>::Scheduler;
    using Mode = Scheduler::DecompositionMode;
    Scheduler::Arguments args{};
    assert(args.decomposition_mode == Mode::Heuristic);

    for (auto mode : {Mode::DataParallel, Mode::SplitK, Mode::StreamK}) {
        args.decomposition_mode = mode;
        assert(args.decomposition_mode == mode);
    }
}
