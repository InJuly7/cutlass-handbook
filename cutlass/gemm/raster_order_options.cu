/* demo-meta
{
  "id": "cutlass.gemm.raster_order_options",
  "learned": false,
  "title": "RasterOrderOptions · 选择 GEMM tile 遍历方向",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "RasterOrderOptions": "通过持久调度器的公开类型选择沿 M、沿 N 或按形状自动选择。"
  },
  "knowledge_points": [
    "用 3 × 8 和 8 × 3 两个 tile 网格核对自动判断，并验证显式方向覆盖判断。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm90_scheduler_params"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/tile_scheduler_params.h>

int main() {
    using Params = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90Params;
    using Options = Params::RasterOrderOptions;
    using Order = Params::RasterOrder;
    assert(Params::get_rasterization_order(3, 8, Options::Heuristic) == Order::AlongM);
    assert(Params::get_rasterization_order(8, 3, Options::Heuristic) == Order::AlongN);
    assert(Params::get_rasterization_order(3, 8, Options::AlongN) == Order::AlongN);
    assert(Params::get_rasterization_order(8, 3, Options::AlongM) == Order::AlongM);
}
