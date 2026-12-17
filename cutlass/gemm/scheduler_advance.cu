/* demo-meta
{
  "id": "cutlass.gemm.scheduler_advance",
  "learned": false,
  "title": "advance_to_next_work · 沿持久 CTA 网格跨步推进",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "advance_to_next_work": "沿持久 CTA 网格跨步推进"
  },
  "knowledge_points": [
    "两 CTA 的网格每次推进两个逻辑 tile. 将每个 CTA 连续得到的三项与线性编号核对."
  ],
  "prerequisites": [
    "cutlass.gemm.streamk_arguments",
    "cutlass.gemm.work_k_tile_count",
    "cutlass.gemm.scheduler_grid_shape",
    "cutlass.gemm.scheduler_current_work"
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
    for (int round = 0; round < 3; ++round) {
        auto work = plan.get_current_work();
        const int id = 2 * round + int(blockIdx.x);
        assert(work.M_idx == id / 3 && work.N_idx == id % 3);
        plan.advance_to_next_work();
    }
    assert(plan.get_current_work().k_tile_count == 0);
}

int main() {
    verify<<<2, 32>>>(make_params());
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
