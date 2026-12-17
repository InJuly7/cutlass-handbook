/* demo-meta
{
  "id": "cutlass.gemm.sm100_mixed_input_smem_atom_layout_scale",
  "learned": false,
  "title": "Sm100MixedInputBlockwiseScaleConfig::smem_atom_layout_scale · 建立 CTA 内的共享内存尺度布局",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm100MixedInputBlockwiseScaleConfig::smem_atom_layout_scale": "建立 CTA 内的共享内存尺度布局"
  },
  "knowledge_points": [
    "核对外轴 16 和 K 轴 32 的尺度分组。组内元素共用一个尺度；切片保留组内轴后两个步长均为零。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm100_mixed_input_blockwise_scale_config",
    "cute.layout.slice",
    "cute.layout.stride"
  ]
}
*/
#include <cutlass/detail/sm100_mixed_dtype_blockwise_layout.hpp>

template<class Sm100MixedInputBlockwiseScaleConfig>
constexpr void verify_scale_layout() {
    using namespace cute;
    constexpr auto full = Sm100MixedInputBlockwiseScaleConfig::smem_atom_layout_scale(
        make_shape(_64{}, _128{}));
    constexpr auto within_group = cute::slice(make_tuple(make_tuple(Underscore{}, 0), make_tuple(Underscore{}, 0)), full);
    static_assert(size<0>(within_group) == 16 && size<1>(within_group) == 32);
    static_assert(stride<0>(within_group) == 0 && stride<1>(within_group) == 0);
    static_assert(within_group(15, 31) == 0);
    static_assert(full(make_tuple(make_tuple(0, 1), make_tuple(0, 1))) == 5);
}

int main() {
    using Scale = cutlass::detail::Sm100MixedInputBlockwiseScaleConfig<16, 32>;
    verify_scale_layout<Scale>();
}
