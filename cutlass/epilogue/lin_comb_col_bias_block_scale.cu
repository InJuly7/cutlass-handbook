/* demo-meta
{
  "id": "cutlass.epilogue.lin_comb_col_bias_block_scale",
  "learned": false,
  "title": "LinCombPerColBiasEltActBlockScaleFactor · 为按列偏置的激活输出配置块缩放",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinCombPerColBiasEltActBlockScaleFactor": "为按列偏置的激活输出配置块缩放"
  },
  "knowledge_points": [
    "验证按列偏置、ReLU 和块缩放能力都生效. 偏置维持 FP32, 输出使用 E2M1."
  ],
  "prerequisites": [
    "cutlass.epilogue.lin_comb_elt_act_block_scale_factor",
    "cutlass.epilogue.lin_comb_per_col_bias"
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
    using Tag = fusion::LinCombPerColBiasEltActBlockScaleFactor<cutlass::epilogue::thread::ReLU, 16, cutlass::float_e2m1_t, float, cutlass::float_ue4m3_t, cutlass::layout::RowMajor, float>;
    static_assert(Tag::IsPerColBiasSupported && Tag::IsEltActSupported && Tag::IsBlockScaleSupported);
    static_assert(std::is_same_v<Tag::ElementBias, float>);
    static_assert(std::is_same_v<Tag::ElementOutput, cutlass::float_e2m1_t>);
}
