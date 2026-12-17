/* demo-meta
{
  "id": "cutlass.gemm.collective_mma_tiled_mma",
  "learned": false,
  "title": "CollectiveMma::TiledMma · 取得主循环选定的乘加计划",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "CollectiveMma::TiledMma": "读取 GEMM 主循环公开的 CuTe 乘加计划类型."
  },
  "knowledge_points": [
    "Hopper 的标准 TMA 调度使用一个 warp group, 协作调度使用两个 warp group. 两种主循环使用同样的 CTA 分块形状, 乘加计划的线程数不同."
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_count_fixed",
    "cutlass.gemm.kernel_tma_warp_specialized",
    "cute.atom.tiled_mma",
    "cute.atom.tile_size"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
namespace Gemm = cutlass::gemm;
using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using TileMNK = Shape<_128, _64, _64>;
using Cluster = Shape<_1, _1, _1>;

template<class Schedule>
using Mainloop = typename Gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    H, Row, 8, H, Row, 8, float, TileMNK, Cluster,
    Gemm::collective::StageCount<3>, Schedule>::CollectiveOp;

template<class Schedule>
using Plan = typename Mainloop<Schedule>::TiledMma;

int main() {
    using CollectiveMma = Mainloop<Gemm::KernelTmaWarpSpecialized>;
    using StandardPlan = CollectiveMma::TiledMma;
    using CooperativePlan = Plan<Gemm::KernelTmaWarpSpecializedCooperative>;
    static_assert(!std::is_same_v<StandardPlan, CooperativePlan>);
    static_assert(size(StandardPlan{}) == 128);
    static_assert(size(CooperativePlan{}) == 256);
    static_assert(tile_size<0>(StandardPlan{}) == 64);
    static_assert(tile_size<0>(CooperativePlan{}) == 128);
}
