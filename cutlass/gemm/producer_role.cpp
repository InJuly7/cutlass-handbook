/* demo-meta
{
  "id": "cutlass.gemm.producer_role",
  "learned": false,
  "title": "ProducerRoleType · 选择生产者的依赖启动时机",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ProducerRoleType": "区分不发出 PDL 信号、处理完工作后发出和前置阶段就发出三种生产者配置."
  },
  "knowledge_points": [
    "核对未声明角色的 kernel 使用默认 Pdl，而显式 EarlyPdl 和 None 的类型配置分别保留."
  ],
  "prerequisites": [
    "cutlass.runtime.launch_dependent_grids"
  ]
}
*/
#include <cutlass/gemm/dependency_roles.hpp>

using Role = cutlass::gemm::ProducerRoleType;
struct DefaultKernel {};
struct EarlyKernel { static constexpr Role ProducerRole = Role::EarlyPdl; };
struct IndependentKernel { static constexpr Role ProducerRole = Role::None; };

int main() {
    using cutlass::gemm::ProducerRoleOrDefault;
    static_assert(ProducerRoleOrDefault<DefaultKernel>::value == Role::Pdl);
    static_assert(ProducerRoleOrDefault<EarlyKernel>::value == Role::EarlyPdl);
    static_assert(ProducerRoleOrDefault<IndependentKernel>::value == Role::None);
}
