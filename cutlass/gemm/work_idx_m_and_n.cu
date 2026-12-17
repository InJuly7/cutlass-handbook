/* demo-meta
{
  "id": "cutlass.gemm.work_idx_m_and_n",
  "learned": false,
  "title": "get_work_idx_m_and_n · 把线性工作编号拆成 M、N tile 坐标",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "get_work_idx_m_and_n": "持久调度器按 cluster 位置、遍历方向与 swizzle 参数还原坐标。"
  },
  "knowledge_points": [
    "沿 N 遍历 2 × 3 个 tile，单 warp 中前 6 个线程验证线性编号与返回坐标。"
  ],
  "prerequisites": [
    "cutlass.gemm.scheduler_grid_shape"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

using Scheduler = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90;

__global__ void verify(Scheduler::Params params) {
    const int index = threadIdx.x;
    if (index < 6) {
        const auto [m, n] = Scheduler::get_work_idx_m_and_n(
            index, params.divmod_cluster_shape_major_, params.divmod_cluster_shape_minor_,
            params.divmod_cluster_blk_major_, params.log_swizzle_size_, params.raster_order_, 0, 0);
        assert(m == index / 3 && n == index % 3);
    }
}

int main() {
    using Tile = cute::Shape<cute::_128, cute::_128, cute::_64>;
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    Scheduler::Arguments args{};
    args.raster_order = Scheduler::RasterOrderOptions::AlongN;
    const auto problem = cute::make_shape(256, 384, 64, 1);
    const auto params = Scheduler::to_underlying_arguments(problem, Tile{}, Cluster{}, {}, args);
    verify<<<1, 32>>>(params);
    const auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
