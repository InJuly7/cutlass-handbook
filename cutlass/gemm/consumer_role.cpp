/* demo-meta
{
  "id": "cutlass.gemm.consumer_role",
  "learned": false,
  "title": "ConsumerRoleType · 选择消费者的依赖等待策略",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ConsumerRoleType": "区分默认 PDL 等待、无需消费前驱输出和按输入 A 或 B 报告有效性的策略."
  },
  "knowledge_points": [
    "核对默认角色与显式 None、ReportValidA、ReportValidB 保留不同配置."
  ],
  "prerequisites": [
    "cutlass.runtime.wait_on_dependent_grids"
  ]
}
*/
#include <cutlass/gemm/dependency_roles.hpp>

using Role = cutlass::gemm::ConsumerRoleType;
struct DefaultKernel {};
template<Role role>
struct ExplicitKernel { static constexpr Role ConsumerRole = role; };

int main() {
    using cutlass::gemm::ConsumerRoleOrDefault;
    static_assert(Role::Default == Role::Pdl);
    static_assert(ConsumerRoleOrDefault<DefaultKernel>::value == Role::Pdl);
    static_assert(ConsumerRoleOrDefault<ExplicitKernel<Role::None>>::value == Role::None);
    static_assert(ConsumerRoleOrDefault<ExplicitKernel<Role::ReportValidA>>::value == Role::ReportValidA);
    static_assert(ConsumerRoleOrDefault<ExplicitKernel<Role::ReportValidB>>::value == Role::ReportValidB);
}
