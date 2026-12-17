/* demo-meta
{
  "id": "cutlass.gemm.sm90_streamk_scheduler_params",
  "learned": false,
  "title": "PersistentTileSchedulerSm90StreamKParams · 检查 Stream-K 未初始化时的参数状态",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PersistentTileSchedulerSm90StreamKParams": "检查 Stream-K 未初始化时的参数状态"
  },
  "knowledge_points": [
    "构造后的工作单元数、Stream-K tile 数为零。用类型断言确认它复用 SM90 普通调度的参数类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm90_scheduler_params"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/kernel/tile_scheduler_params.h>

using namespace cute;
namespace ks = cutlass::gemm::kernel::detail;

int main() {
    using Params = ks::PersistentTileSchedulerSm90StreamKParams;
    Params config{};
    assert(config.units_per_problem_ == 0 && config.sk_tiles_ == 0);
    assert(config.sk_units_ == 0 && config.reduction_workspace_ == nullptr);
    static_assert(std::is_same_v<typename Params::UnderlyingParams, ks::PersistentTileSchedulerSm90Params>);
}
