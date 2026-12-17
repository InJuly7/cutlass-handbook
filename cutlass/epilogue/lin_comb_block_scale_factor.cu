/* demo-meta
{
  "id": "cutlass.epilogue.lin_comb_block_scale_factor",
  "learned": false,
  "title": "LinCombBlockScaleFactor · 指定块缩放尾处理的缩放因子格式",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinCombBlockScaleFactor": "指定块缩放尾处理的缩放因子格式"
  },
  "knowledge_points": [
    "核对每 32 个元素共用一个缩放因子. 缩放因子为 UE8M0, 按行主序存放."
  ],
  "prerequisites": [
    "cutlass.epilogue.fusion_linear_combination",
    "cutlass.numeric.float_e2m1_t",
    "cutlass.numeric.float_ue8m0_t",
    "cutlass.layout.row_major"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;
namespace fusion = cutlass::epilogue::fusion;

int main() {
    using Tag = fusion::LinCombBlockScaleFactor<32, cutlass::float_e2m1_t, float, cutlass::float_ue8m0_t>;
    static_assert(Tag::SFVecSize == 32 && Tag::IsBlockScaleSupported);
    static_assert(std::is_same_v<Tag::ElementBlockScaleFactor, cutlass::float_ue8m0_t>);
    static_assert(std::is_same_v<Tag::GmemLayoutTagScalefactor, cutlass::layout::RowMajor>);
}
