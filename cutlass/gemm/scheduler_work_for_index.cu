/* demo-meta
{
  "id": "cutlass.gemm.scheduler_work_for_index",
  "learned": false,
  "title": "get_current_work_for_linear_idx · 由线性工作编号查询当前 tile",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "get_current_work_for_linear_idx": "由线性工作编号查询当前 tile"
  },
  "knowledge_points": [
    "对 2×3 个输出 tile 逐一校验沿 N 遍历的坐标和完整的 4 段 K. 编号等于 6 时没有有效工作."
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

Scheduler::Params make_params() {
    Scheduler::Arguments args{};
    args.raster_order = Scheduler::RasterOrderOptions::AlongN;
    args.decomposition_mode = Scheduler::DecompositionMode::DataParallel;
    const auto problem = cute::make_shape(256, 384, 256, 1);
    return Scheduler::to_underlying_arguments(problem, Tile{}, Cluster{}, {0, 16}, args, nullptr);
}

__global__ void verify(Scheduler::Params params) {
    int id = threadIdx.x;
    if (id > 6) return;
    uint32_t iteration = 0;
    auto work = Scheduler::get_current_work_for_linear_idx(iteration, id, dim3(0, 0, 0), params);
    if (id == 6) assert(work.k_tile_count == 0);
    else {
        assert(work.M_idx == id / 3 && work.N_idx == id % 3);
        assert(work.K_idx == 0 && work.k_tile_count == 4);
    }
}

int main() {
    verify<<<1, 32>>>(make_params());
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
