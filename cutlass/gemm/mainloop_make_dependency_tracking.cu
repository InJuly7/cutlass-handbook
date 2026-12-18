/* demo-meta
{
  "id": "cutlass.gemm.mainloop_make_dependency_tracking",
  "learned": false,
  "title": "collective::make_dependency_tracking · 为 Rubin 主循环重写依赖角色",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "collective::make_dependency_tracking": "保持同一密集主循环的其余模板参数，把分派策略替换成带生产者和消费者角色的类型。"
  },
  "knowledge_points": [
    "仅实例化类型重写，断言流水级数、集群形状及 EarlyPdl、Pdl 角色与预期策略一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.mainloop_sm107_dense_dispatch",
    "cutlass.gemm.collective_builder"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/dependency_tracking.hpp>

namespace G = cutlass::gemm;
namespace collective = cutlass::gemm::collective;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
using BasePolicy = G::MainloopSm100TmaUmmaWarpSpecialized<2, 3, 2, Cluster, cutlass::arch::Sm107>;

template<class Policy>
using Mainloop = collective::CollectiveMma<Policy, void, void, void, void, void, void,
    void, void, void, void, void, void, void, void>;

int main() {
    using Source = Mainloop<BasePolicy>;
    using Tracked = collective::make_dependency_tracking<
        Source, G::ProducerRoleType::EarlyPdl, G::ConsumerRoleType::Pdl>;
    using Expected = Mainloop<G::MainloopSm107TmaUmmaWarpSpecialized<
        2, 3, 2, Cluster, false, cutlass::arch::Sm107,
        G::ProducerRoleType::EarlyPdl, G::ConsumerRoleType::Pdl>>;
    static_assert(std::is_same_v<Tracked, Expected>);
}
