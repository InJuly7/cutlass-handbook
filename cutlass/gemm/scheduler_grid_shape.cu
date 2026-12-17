/* demo-meta
{
  "id": "cutlass.gemm.scheduler_grid_shape",
  "learned": false,
  "title": "Scheduler::get_grid_shape · 由 SM 数确定实际启动网格",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "Scheduler::get_grid_shape": "持久调度器根据 tile 数、遍历方向、cluster 形状及硬件容量配置启动网格。"
  },
  "knowledge_points": [
    "将模拟硬件上限设为 4 个 SM，核对 6 个逻辑 tile 由 4 个 CTA 负责时沿 N 的启动网格。"
  ],
  "prerequisites": [
    "cutlass.gemm.tiled_cta_shape",
    "cutlass.gemm.raster_order_options",
    "cutlass.runtime.kernel_info",
    "cutlass.epilogue.underlying"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

int main() {
    using Scheduler = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90;
    using Tile = cute::Shape<cute::_128, cute::_128, cute::_32>;
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    const auto problem = cute::make_shape(256, 384, 64, 1);
    const auto logical = Scheduler::get_tiled_cta_shape_mnl(problem, Tile{}, Cluster{});
    assert(logical.x * logical.y * logical.z == 6);

    cutlass::KernelHardwareInfo hardware{};
    hardware.sm_count = 4;
    Scheduler::Arguments args{};
    args.raster_order = Scheduler::RasterOrderOptions::AlongN;
    const auto params = Scheduler::to_underlying_arguments(problem, Tile{}, Cluster{}, hardware, args);
    const auto launch = Scheduler::get_grid_shape(params, problem, Tile{}, Cluster{}, hardware, args);
    assert(launch.x == 1 && launch.y == 4 && launch.z == 1);
}
