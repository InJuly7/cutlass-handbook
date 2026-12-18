/* demo-meta
{
  "id": "cutlass.gemm.sm100_block_scaled_dispatch",
  "learned": false,
  "title": "MainloopSm100TmaUmmaWarpSpecializedBlockScaled · 配置 SM100 按块缩放主循环的缓冲级数",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MainloopSm100TmaUmmaWarpSpecializedBlockScaled": "配置 SM100 按块缩放主循环的缓冲级数"
  },
  "knowledge_points": [
    "对比累加器流水线为一级和两级的策略。一级会标记累加重叠，两级不会。",
    "MainloopSm100TmaUmmaWarpSpecializedBlockScaled::Stages 是 A/B 与尺度加载的流水线级数，保持为 3 时仍可独立调整累加器流水线。"
  ],
  "prerequisites": [],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

using namespace cute;

int main() {
    using One = cutlass::gemm::MainloopSm100TmaUmmaWarpSpecializedBlockScaled<3,2,1>;
    using Two = cutlass::gemm::MainloopSm100TmaUmmaWarpSpecializedBlockScaled<3,2,2>;
    static_assert(One::Stages==3 && Two::Stages==3);
    static_assert(One::IsOverlappingAccum && !Two::IsOverlappingAccum);
    static_assert(!std::is_same_v<typename One::Schedule,typename Two::Schedule>);
}
