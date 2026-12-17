/* demo-meta
{
  "id": "cutlass.gemm.kernel_tile_scheduler",
  "learned": false,
  "title": "GemmUniversal::TileScheduler · 读取分组 GEMM 选择的调度器",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversal::TileScheduler": "公开由 GEMM 内核选择的 tile 调度器类型."
  },
  "knowledge_points": [
    "在 Hopper 指针数组分组 GEMM 中核对调度器的 Arguments 与内核参数里的 scheduler 类型一致."
  ],
  "prerequisites": [
    "cutlass.gemm.adapter_gemm_kernel",
    "cutlass.gemm.group_problem_shape",
    "cutlass.gemm.kernel_ptr_array_cooperative",
    "cutlass.gemm.ptr_array_tma_warp_specialized_cooperative",
    "cutlass.gemm.streamk_arguments",
    "cutlass.gemm.gemm_universal_arguments"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/group_array_problem_shape.hpp>

using namespace cute;
namespace Gemm = cutlass::gemm;
namespace Epi = cutlass::epilogue::collective;

using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using TileMNK = Shape<_128, _128, _64>;
using Cluster = Shape<_1, _1, _1>;
using Problem = Gemm::GroupProblemShape<Shape<int, int, int>>;

using End = Epi::CollectiveBuilder<Arch, Op, TileMNK, Cluster, Epi::EpilogueTileAuto,
    float, float, H, Row*, 8, H, Col*, 8, cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative>::CollectiveOp;
using Stages = Gemm::collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = Gemm::collective::CollectiveBuilder<Arch, Op, H, Row*, 8, H, Row*, 8,
    float, TileMNK, Cluster, Stages, Gemm::KernelPtrArrayTmaWarpSpecializedCooperative>::CollectiveOp;

int main() {
    using GemmUniversal = Gemm::kernel::GemmUniversal<Problem, Main, End>;
    using Scheduler = GemmUniversal::TileScheduler;
    static_assert(std::is_same_v<typename Scheduler::Arguments, decltype(GemmUniversal::Arguments{}.scheduler)>);
}
