/* demo-meta
{
  "id": "cutlass.gemm.scheduler_compute_epilogue",
  "learned": false,
  "title": "compute_epilogue · 判断工作项何时写最终输出",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "compute_epilogue": "判断工作项何时写最终输出"
  },
  "knowledge_points": [
    "分别核对中间分片、最后分片与独立规约工作. 独立规约开启后, 最后 K 分片将尾处理交给规约工作."
  ],
  "prerequisites": [
    "cutlass.gemm.streamk_arguments",
    "cutlass.gemm.work_k_tile_count",
    "cutlass.gemm.scheduler_grid_shape",
    "cutlass.gemm.requires_separate_reduction"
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

Scheduler::Params make_params() {
    Scheduler::Arguments args{};
    args.raster_order = Scheduler::RasterOrderOptions::AlongN;
    args.decomposition_mode = Scheduler::DecompositionMode::DataParallel;
    const auto problem = cute::make_shape(256, 384, 256, 1);
    return Scheduler::to_underlying_arguments(problem, Tile{}, Cluster{}, {0, 16}, args, nullptr);
}

int main() {
    auto params = make_params();
    Scheduler::WorkTileInfo work{};
    work.K_idx = 0;
    work.k_tile_count = 2;
    assert(!Scheduler::compute_epilogue(work, params));
    work.K_idx = 2;
    assert(Scheduler::compute_epilogue(work, params));
    params.separate_reduction_units_ = 1;
    assert(!Scheduler::compute_epilogue(work, params));
    work.is_separate_reduction = true;
    work.k_tile_count = 0;
    assert(Scheduler::compute_epilogue(work, params));
}
