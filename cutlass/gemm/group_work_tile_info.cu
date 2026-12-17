/* demo-meta
{
  "id": "cutlass.gemm.group_work_tile_info",
  "learned": false,
  "title": "GroupedScheduler::WorkTileInfo · 读取分组调度器的工作项",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "GroupedScheduler::WorkTileInfo": "SM90 分组工作项保存 tile 的 M、N 坐标，L 则标识问题组。有效状态由整数位记录。"
  },
  "knowledge_points": [
    "验证一个分配给第 2 组的工作项和一个调度结束标记。"
  ],
  "prerequisites": [
    "cutlass.gemm.work_tile_info",
    "cutlass.gemm.group_problem_shape"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

int main() {
    using Groups = cutlass::gemm::GroupProblemShape<cute::Shape<int, int, int>>;
    using GroupedScheduler = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90Group<Groups, 2>;
    using Work = GroupedScheduler::WorkTileInfo;
    const Work next{1, 3, 2, 1};
    assert(next.is_valid() && next.L_idx == 2);
    assert(next.M_idx == 1 && next.N_idx == 3);
    const Work finished = Work::invalid_work_tile();
    assert(!finished.is_valid() && finished.L_idx == -1);
}
