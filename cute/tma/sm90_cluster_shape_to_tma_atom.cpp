/* demo-meta
{
  "id": "cute.tma.sm90_cluster_shape_to_tma_atom",
  "learned": false,
  "title": "sm90_cluster_shape_to_tma_atom - 从单轴 CTA 集群大小选择 TMA 加载类型",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "sm90_cluster_shape_to_tma_atom": "从单轴 CTA 集群大小选择 TMA 加载类型"
  },
  "knowledge_points": [
    "静态集群轴为 1 时选择普通加载, 轴为 2 时选择 multicast."
  ],
  "prerequisites": [
    "cute.arch.sm90_tma_load",
    "cute.tma.multicast",
    "cute.layout.int"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/builders/sm90_common.inl>
using namespace cute;
int main() {
    using cutlass::gemm::collective::detail::sm90_cluster_shape_to_tma_atom;
    static_assert(std::is_same_v<decltype(sm90_cluster_shape_to_tma_atom(_1{})), SM90_TMA_LOAD>);
    static_assert(std::is_same_v<decltype(sm90_cluster_shape_to_tma_atom(_2{})), SM90_TMA_LOAD_MULTICAST>);
}
