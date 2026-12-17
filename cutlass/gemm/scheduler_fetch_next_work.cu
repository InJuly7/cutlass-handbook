/* demo-meta
{
  "id": "cutlass.gemm.scheduler_fetch_next_work",
  "learned": false,
  "title": "fetch_next_work · 由当前工作取得下一工作项",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "fetch_next_work": "由当前工作取得下一工作项"
  },
  "knowledge_points": [
    "数据并行模式下, 取得下一个 CTA 网格步长对应的坐标并检查返回的推进标志."
  ],
  "prerequisites": [
    "cutlass.gemm.streamk_arguments",
    "cutlass.gemm.work_k_tile_count",
    "cutlass.gemm.scheduler_grid_shape",
    "cutlass.gemm.scheduler_initial_work",
    "cutlass.gemm.scheduler_advance",
    "cutlass.gemm.scheduler_continue_work"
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

__global__ void verify(Scheduler::Params params) {
    if (threadIdx.x != 0) return;
    Scheduler plan(params);
    auto current = plan.initial_work_tile_info(Cluster{});
    auto [next, advance_pipe] = plan.fetch_next_work(current);
    const int id = int(blockIdx.x) + 2;
    assert(next.M_idx == id / 3 && next.N_idx == id % 3);
    assert(advance_pipe);
}

int main() {
    verify<<<2, 32>>>(make_params());
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
