/* demo-meta
{
  "id": "cutlass.gemm.scheduler_continue_work",
  "learned": false,
  "title": "continue_current_work · 判断当前工作是否还有剩余 K 段",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "continue_current_work": "判断当前工作是否还有剩余 K 段"
  },
  "knowledge_points": [
    "对比一个数据并行工作与跨两个输出 tile 的 Stream-K 工作. 前者第一次返回 false, 后者先切换到另一个输出 tile, 再耗尽剩余 K 段."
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

Scheduler::Params make_params(bool stream_k) {
    Scheduler::Arguments args{};
    args.raster_order = Scheduler::RasterOrderOptions::AlongN;
    args.decomposition_mode = stream_k ? Scheduler::DecompositionMode::StreamK
                                      : Scheduler::DecompositionMode::DataParallel;
    const auto problem = cute::make_shape(256, 384, stream_k ? 4096 : 256, 1);
    return Scheduler::to_underlying_arguments(problem, Tile{}, Cluster{}, {0, 4}, args, nullptr);
}

__global__ void verify(Scheduler::Params params, bool stream_k) {
    if (threadIdx.x != 0) return;
    Scheduler plan(params);
    auto work = plan.get_current_work();
    if (stream_k) {
        assert(work.k_tile_count == 32 && work.k_tile_remaining == 96);
        int first_n = work.N_idx;
        auto more = plan.continue_current_work(work);
        assert(more && work.N_idx != first_n);
        assert(work.k_tile_count == 64 && work.k_tile_remaining == 64);
    } else {
        assert(work.k_tile_count == 4 && work.k_tile_remaining == 4);
    }
    auto more = plan.continue_current_work(work);
    assert(!more && work.k_tile_remaining == 0);
}

int main() {
    verify<<<1, 32>>>(make_params(false), false);
    verify<<<1, 32>>>(make_params(true), true);
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
