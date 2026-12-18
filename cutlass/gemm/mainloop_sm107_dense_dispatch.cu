/* demo-meta
{
  "id": "cutlass.gemm.mainloop_sm107_dense_dispatch",
  "learned": false,
  "title": "MainloopSm107TmaUmmaWarpSpecialized · 指定 Rubin 主循环的依赖角色",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MainloopSm107TmaUmmaWarpSpecialized": "在密集 TMA 主循环策略中指定生产者、消费者以及是否复用 B。"
  },
  "knowledge_points": [
    "核对 EarlyPdl、Pdl 两个角色和关掉 B 复用的静态配置。"
  ],
  "prerequisites": [
    "cutlass.gemm.mainloop_sm100_dense_dispatch",
    "cutlass.arch.sm107_arch_tag",
    "cutlass.gemm.producer_role",
    "cutlass.gemm.consumer_role"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

int main() {
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    namespace Gemm = cutlass::gemm;
    using Policy = Gemm::MainloopSm107TmaUmmaWarpSpecialized<
        2, 3, 2, Cluster, false, cutlass::arch::Sm107,
        Gemm::ProducerRoleType::EarlyPdl, Gemm::ConsumerRoleType::Pdl>;
    static_assert(Policy::Stages == 2 && !Policy::WithBreuse);
    static_assert(std::is_same_v<Policy::ArchTag, cutlass::arch::Sm107>);
    static_assert(Policy::ProducerRole == Gemm::ProducerRoleType::EarlyPdl);
    static_assert(Policy::ConsumerRole == Gemm::ConsumerRoleType::Pdl);
}
