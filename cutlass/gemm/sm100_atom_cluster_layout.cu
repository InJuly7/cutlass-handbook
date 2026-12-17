/* demo-meta
{
  "id": "cutlass.gemm.sm100_atom_cluster_layout",
  "learned": false,
  "title": "组合 · 为单 CTA 和双 CTA 的 SM100 MMA 划分集群",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "在同一个 4×2×1 CTA 集群内，单 CTA atom 的 V 轴长为 1，双 CTA atom 的 V 轴长为 2。",
    "用 AtomThrID 划分集群后，双 CTA 的两个 V 坐标对应原 M 轴相邻的两个 CTA。"
  ],
  "prerequisites": [
    "cute.atom.tiled_mma_atom_thr_id",
    "cute.arch.sm100_mma_f16bf16_ss",
    "cute.arch.sm100_mma_f16bf16_2x1sm_ss",
    "cute.tensor.tiled_divide",
    "cute.tensor.make_tile",
    "cute.layout.make_layout",
    "cute.layout.make_shape",
    "cute.layout.size",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/tensor.hpp>

template<class Operation, class ClusterLayout>
constexpr auto layout_for(ClusterLayout cluster) {
    using TiledMMA = decltype(cute::make_tiled_mma(Operation{}));
    return cute::tiled_divide(cluster, cute::make_tile(typename TiledMMA::AtomThrID{}));
}

int main() {
    using namespace cute;
    using Fp16 = cutlass::half_t;
    constexpr auto Major = UMMA::Major::K;
    using OneCta = SM100_MMA_F16BF16_SS<Fp16, Fp16, float, 64, 64, Major, Major>;
    using TwoCta = SM100_MMA_F16BF16_2x1SM_SS<Fp16, Fp16, float, 128, 64, Major, Major>;
    constexpr auto cluster = make_layout(make_shape(_4{}, _2{}, _1{}));
    constexpr auto grouped_single = layout_for<OneCta>(cluster);
    constexpr auto grouped_pair = layout_for<TwoCta>(cluster);
    static_assert(size<0>(grouped_single) == 1 && size<1>(grouped_single) == 4);
    static_assert(size<0>(grouped_pair) == 2 && size<1>(grouped_pair) == 2);
    static_assert(grouped_pair(_0{}, _1{}, _1{}, _0{}) == cluster(_2{}, _1{}, _0{}));
    static_assert(grouped_pair(_1{}, _1{}, _1{}, _0{}) == cluster(_3{}, _1{}, _0{}));
}
