/* demo-meta
{
  "id": "cutlass.gemm.scheduler_initial_work",
  "learned": false,
  "title": "initial_work_tile_info · 启动时取得第一个 tile",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "initial_work_tile_info": "启动时取得第一个 tile"
  },
  "knowledge_points": [
    "两个 CTA 分别从沿 N 遍历的前两个工作项开始, 检查返回坐标及 K 迭代数."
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
    auto work = plan.initial_work_tile_info(Cluster{});
    assert(work.M_idx == 0 && work.N_idx == int(blockIdx.x));
    assert(work.k_tile_count == 4);
}

int main() {
    verify<<<2, 32>>>(make_params());
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
