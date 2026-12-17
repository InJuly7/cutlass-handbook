/* demo-meta
{
  "id": "cutlass.gemm.streamk_arguments",
  "learned": false,
  "title": "TileScheduler::Arguments · 设置 K 拆分与遍历方向",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TileScheduler::Arguments": "传递拆分数、重排上限、块遍历方向和分解模式. 用明确的枚举选择沿 N 遍历与 Split-K."
  },
  "knowledge_points": [
    "把两个拆分和沿 N 遍历写到独立的调度参数中. 这里只检查参数, 不运行 GEMM."
  ],
  "prerequisites": [
    "cutlass.gemm.streamk_scheduler",
    "cutlass.gemm.raster_order_options",
    "cutlass.gemm.decomposition_mode"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

using namespace cute;

int main() {
    using TileScheduler = typename cutlass::gemm::kernel::detail::TileSchedulerSelector<
        cutlass::gemm::StreamKScheduler, cutlass::arch::Sm90,
        Shape<_128, _128, _64>, Shape<_1, _1, _1>>::Scheduler;
    TileScheduler::Arguments args{};
    args.splits = 2;
    args.raster_order = TileScheduler::RasterOrderOptions::AlongN;
    args.decomposition_mode = TileScheduler::DecompositionMode::SplitK;
    assert(args.splits == 2);
    assert(args.decomposition_mode == TileScheduler::DecompositionMode::SplitK);
    assert(args.raster_order == TileScheduler::RasterOrderOptions::AlongN);
}
