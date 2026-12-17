/* demo-meta
{
  "id": "cutlass.gemm.sm100_tma_atom_b",
  "learned": false,
  "title": "sm100_cluster_shape_to_tma_atom_B · 为 B 的 cluster 广播选择 TMA 指令",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "sm100_cluster_shape_to_tma_atom_B": "为 B 的 cluster 广播选择 TMA 指令"
  },
  "knowledge_points": [
    "在 2 SM MMA 中比较 cluster 的 M 维为 2 与 4 时，B 分别选用直接加载与 multicast。"
  ],
  "prerequisites": [
    "cute.tma.sm100_tma_2sm_load",
    "cute.tma.sm100_tma_2sm_load_multicast",
    "cute.layout.shape"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/builders/sm100_common.inl>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
namespace cg = cutlass::gemm;

int main() {
    using namespace cg::collective::detail;
    using Pair = Layout<_2>;
    using Direct = decltype(sm100_cluster_shape_to_tma_atom_B(Shape<_2,_1,_1>{}, Pair{}));
    using Multicast = decltype(sm100_cluster_shape_to_tma_atom_B(Shape<_4,_1,_1>{}, Pair{}));
    static_assert(std::is_same_v<Direct, SM100_TMA_2SM_LOAD>);
    static_assert(std::is_same_v<Multicast, SM100_TMA_2SM_LOAD_MULTICAST>);
}
