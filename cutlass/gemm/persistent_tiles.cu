/* demo-meta
{
  "id": "cutlass.gemm.persistent_tiles",
  "learned": false,
  "title": "组合 · 跟踪持久化 GEMM 的 tile 分派",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "通过 GEMM 选定调度器. 在 AlongN 下用 2 个 CTA 覆盖 6 个输出 tile, 核对每轮坐标与终止标记."
  ],
  "prerequisites": [
    "cutlass.gemm.kernel_pingpong",
    "cutlass.gemm.persistent_scheduler",
    "cutlass.epilogue.underlying",
    "cutlass.runtime.kernel_info",
    "cutlass.gemm.raster_order_options",
    "cutlass.gemm.work_tile_info",
    "cutlass.gemm.scheduler_advance"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/host_tensor.h>

using namespace cute;
using namespace cutlass::gemm;
namespace epi = cutlass::epilogue::collective;
using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _128, _64>;
using Cluster = Shape<_1, _1, _1>;

using End = epi::CollectiveBuilder<Arch, Op, TileShape, Cluster, epi::EpilogueTileAuto,
    float, float, H, Col, 8, H, Col, 8, cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using Schedule = KernelTmaWarpSpecializedPingpong;
using Stages = collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = collective::CollectiveBuilder<Arch, Op, H, Row, 8, H, Col, 8, float,
    TileShape, Cluster, Stages, Schedule>::CollectiveOp;
using Kernel = kernel::GemmUniversal<Shape<int,int,int,int>, Main, End, PersistentScheduler>;
using Scheduler = Kernel::TileScheduler;

__global__ void verify(Scheduler::Params params) {
    if (threadIdx.x == 0) {
        Scheduler scheduler(params);
        for (int i = 0; i < 3; ++i) {
            Scheduler::WorkTileInfo work = scheduler.get_current_work();
            int linear = blockIdx.x + 2*i;
            assert(work.is_valid());
            assert(work.M_idx == linear / 3 && work.N_idx == linear % 3 && work.L_idx == 0);
            scheduler.advance_to_next_work();
        }
        assert(!scheduler.get_current_work().is_valid());
    }
}

int main() {
    Scheduler::Arguments args;
    args.raster_order = Scheduler::RasterOrderOptions::AlongN;
    auto params = Scheduler::to_underlying_arguments(make_shape(256, 384, 64, 1),
                                                      TileShape{}, Cluster{}, {}, args);
    verify<<<2, 32>>>(params);
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
