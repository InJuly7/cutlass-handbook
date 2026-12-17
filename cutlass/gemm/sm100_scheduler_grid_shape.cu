/* demo-meta
{
  "id": "cutlass.gemm.sm100_scheduler_grid_shape",
  "learned": false,
  "title": "BlackwellScheduler::get_grid_shape · 计算 Blackwell 动态调度的启动网格",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "BlackwellScheduler::get_grid_shape": "动态持久调度器用逻辑 CTA 网格构造启动尺寸，并在沿 N 遍历时按 cluster 维度转置。"
  },
  "knowledge_points": [
    "使用 2 × 3 个逻辑 tile 检查沿 N 时网格转成 3 × 2。该断言在主机运行。"
  ],
  "prerequisites": [
    "cutlass.gemm.scheduler_grid_shape"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

int main() {
    using Tile = cute::Shape<cute::_128, cute::_128, cute::_64>;
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using BlackwellScheduler = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm100<Cluster, 2>;
    const auto problem = cute::make_shape(256, 384, 64, 1);
    cutlass::KernelHardwareInfo hardware{};
    hardware.sm_count = 4;
    BlackwellScheduler::Arguments args{};
    args.raster_order = BlackwellScheduler::RasterOrderOptions::AlongN;
    const auto params = BlackwellScheduler::to_underlying_arguments(problem, Tile{}, Cluster{}, hardware, args);
    const auto grid = BlackwellScheduler::get_grid_shape(params, problem, Tile{}, Cluster{}, hardware, args);
    assert(grid.x == 3 && grid.y == 2 && grid.z == 1);
}
