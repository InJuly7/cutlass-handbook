/* demo-meta
{
  "id": "cutlass.epilogue.scaled_lin_comb_row_bias_amax_aux",
  "learned": false,
  "title": "ScaledLinCombPerRowBiasEltActAmaxAux · 描述带激活前辅助输出和最大绝对值的尾处理",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ScaledLinCombPerRowBiasEltActAmaxAux": "描述带激活前辅助输出和最大绝对值的尾处理"
  },
  "knowledge_points": [
    "核对辅助结果、最大绝对值和按行偏置的能力位. 主输出、辅助输出和 amax 可以采用不同类型."
  ],
  "prerequisites": [
    "cutlass.epilogue.lin_comb_elt_act",
    "cutlass.epilogue.lin_comb_per_row_bias",
    "cutlass.numeric.half_t",
    "cutlass.numeric.bf16",
    "cutlass.layout.column_major"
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
    using Tag = fusion::ScaledLinCombPerRowBiasEltActAmaxAux<cutlass::layout::ColumnMajor, cutlass::epilogue::thread::ReLU, cutlass::half_t, float, cutlass::bfloat16_t>;
    static_assert(Tag::IsAuxOutSupported && Tag::IsAbsMaxSupported && Tag::IsPerRowBiasSupported);
    static_assert(std::is_same_v<Tag::ElementOutput, cutlass::half_t>);
    static_assert(std::is_same_v<Tag::ElementAux, cutlass::bfloat16_t>);
    static_assert(std::is_same_v<Tag::ElementAmax, float>);
}
