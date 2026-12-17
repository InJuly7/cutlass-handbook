/* demo-meta
{
  "id": "cutlass.gemm.work_tile_info",
  "learned": false,
  "title": "WorkTileInfo · 表示持久调度器的当前输出 tile",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "WorkTileInfo": "SM90 静态持久调度的工作项保存 M、N、批次坐标及有效位。"
  },
  "knowledge_points": [
    "检查明确分派的 tile 和无效工作项，再验证 Blackwell 动态持久调度器复用同一类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.persistent_scheduler"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

int main() {
    using Scheduler = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90;
    using Work = Scheduler::WorkTileInfo;
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using Blackwell = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm100<Cluster, 2>;
    static_assert(std::is_same_v<Work, Blackwell::WorkTileInfo>);
    const Work active{2, 3, 1, true};
    assert(active.is_valid());
    assert(active.M_idx == 2 && active.N_idx == 3 && active.L_idx == 1);
    assert(!Work::invalid_work_tile().is_valid());
}
