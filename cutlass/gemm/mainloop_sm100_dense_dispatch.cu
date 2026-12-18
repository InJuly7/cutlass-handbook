/* demo-meta
{
  "id": "cutlass.gemm.mainloop_sm100_dense_dispatch",
  "learned": false,
  "title": "MainloopSm100TmaUmmaWarpSpecialized · 配置密集 TMA 主循环的分派类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MainloopSm100TmaUmmaWarpSpecialized": "用模板参数确定主循环流水级数、集群形状与架构标签。"
  },
  "knowledge_points": [
    "以编译期断言核对两级主循环、单 CTA 集群和 SM100 标签。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm100",
    "cute.layout.shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

int main() {
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using Policy = cutlass::gemm::MainloopSm100TmaUmmaWarpSpecialized<
        2, 3, 2, Cluster, cutlass::arch::Sm100>;
    static_assert(Policy::Stages == 2);
    static_assert(std::is_same_v<Policy::ClusterShape, Cluster>);
    static_assert(std::is_same_v<Policy::ArchTag, cutlass::arch::Sm100>);
}
