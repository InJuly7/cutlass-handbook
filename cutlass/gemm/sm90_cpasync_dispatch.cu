/* demo-meta
{
  "id": "cutlass.gemm.sm90_cpasync_dispatch",
  "learned": false,
  "title": "MainloopSm90CpAsyncGmmaWarpSpecialized · SM90 cp.async 主循环策略公开常量 Stages",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MainloopSm90CpAsyncGmmaWarpSpecialized": "SM90 cp.async 主循环策略公开常量 Stages"
  },
  "knowledge_points": [
    "以两个不同的主循环槽数实例化同一个策略，核对 Stages 和调度标签。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cutlass.gemm.cpasync_cooperative",
    "cutlass.gemm.cpasync_pingpong",
    "cutlass.gemm.sm90"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

namespace G=cutlass::gemm;
using Cluster=cute::Shape<cute::_1,cute::_1,cute::_1>;

int main() {
    using Two=G::MainloopSm90CpAsyncGmmaWarpSpecialized<
        2,Cluster,G::KernelCpAsyncWarpSpecializedCooperative>;
    using Four=G::MainloopSm90CpAsyncGmmaWarpSpecialized<
        4,Cluster,G::KernelCpAsyncWarpSpecializedPingpong>;
    static_assert(Two::Stages==2 && Four::Stages==4);
    static_assert(std::is_same_v<typename Two::ArchTag,cutlass::arch::Sm90>);
    static_assert(std::is_same_v<typename Two::Schedule,G::KernelCpAsyncWarpSpecializedCooperative>);
    static_assert(std::is_same_v<typename Four::Schedule,G::KernelCpAsyncWarpSpecializedPingpong>);
}
