/* demo-meta
{
  "id": "cutlass.gemm.sm120_block_scaled_dispatch",
  "learned": false,
  "title": "MainloopSm120TmaWarpSpecializedBlockScaled · SM120 块缩放 TMA 主循环的分派策略",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MainloopSm120TmaWarpSpecializedBlockScaled": "SM120 块缩放 TMA 主循环的分派策略"
  },
  "knowledge_points": [
    "核对 Stages 随 A/B 共享存储级数变化，且调度器流水线级数可独立设置。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cutlass.gemm.sm120_nvf4"
  ],
  "cuda_arch": "sm_120a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

namespace G=cutlass::gemm;
using Cluster=cute::Shape<cute::_1,cute::_1,cute::_1>;

int main() {
    using Two=G::MainloopSm120TmaWarpSpecializedBlockScaled<
        2,3,Cluster,G::KernelTmaWarpSpecializedNvf4Sm120>;
    using Four=G::MainloopSm120TmaWarpSpecializedBlockScaled<
        4,3,Cluster,G::KernelTmaWarpSpecializedNvf4Sm120>;
    static_assert(Two::Stages==2 && Four::Stages==4);
    static_assert(Two::SchedulerPipelineStageCount==3);
    static_assert(Four::SchedulerPipelineStageCount==3);
    static_assert(std::is_same_v<typename Four::ArchTag,cutlass::arch::Sm120>);
    static_assert(std::is_same_v<typename Four::Schedule,G::KernelTmaWarpSpecializedNvf4Sm120>);
}
