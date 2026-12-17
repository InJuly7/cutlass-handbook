/* demo-meta
{
  "id": "cutlass.gemm.sm100_ptr_array_blockwise_1sm",
  "learned": false,
  "title": "KernelPtrArrayTmaWarpSpecializedBlockwise1SmSm100 · 构造 1 SM 指针数组缩放主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelPtrArrayTmaWarpSpecializedBlockwise1SmSm100": "在分组 GEMM 中为每组传入输入矩阵与分块缩放布局."
  },
  "knowledge_points": [
    "验证生成的 atom 覆盖 1 个 CTA, 并保留 A/B 缩放布局."
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cute.layout.size",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.gemm.sm100_blockwise_scale_config",
    "cute.arch.float_e4m3",
    "cutlass.epilogue.tuple",
    "cutlass.gemm.sm100"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using E = cutlass::float_e4m3_t;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<128>, cute::_128, cute::_128>;
    using Cluster = cute::Shape<cute::Int<1>, cute::_1, cute::_1>;
    using Scale = cutlass::detail::Sm100BlockwiseScaleConfig<128, 128, 128>;
    using ScaleA = decltype(Scale::deduce_layoutSFA());
    using ScaleB = decltype(Scale::deduce_layoutSFB());
    using Schedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedBlockwise1SmSm100;
    using Main = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
        E, cute::tuple<Row*, ScaleA*>, 16, E, cute::tuple<Col*, ScaleB*>, 16,
        float, Tile, Cluster, cutlass::gemm::collective::StageCountAuto, Schedule>::CollectiveOp;
    using Mma = typename Main::TiledMma;
    static_assert(cute::size(typename Mma::AtomThrID{}) == 1);
    static_assert(std::is_same_v<typename Main::InternalLayoutSFA, ScaleA>);
    static_assert(std::is_same_v<typename Main::InternalLayoutSFB, ScaleB>);
}
