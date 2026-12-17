/* demo-meta
{
  "id": "cutlass.epilogue.scaled_lin_comb_row_bias_element_amax",
  "learned": false,
  "title": "ScaledLinCombPerRowBiasEltActAmaxAux::ElementAmax · 取得尾处理的最大绝对值类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ScaledLinCombPerRowBiasEltActAmaxAux::ElementAmax": "读取接收最大绝对值的元素类型."
  },
  "knowledge_points": [
    "分别检查 amax 类型随计算类型默认采用 float, 以及显式指定后采用 double."
  ],
  "prerequisites": [
    "cutlass.epilogue.scaled_lin_comb_row_bias_amax_aux"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

namespace fusion = cutlass::epilogue::fusion;

int main() {
    using ScaledLinCombPerRowBiasEltActAmaxAux = fusion::ScaledLinCombPerRowBiasEltActAmaxAux<
        cutlass::layout::ColumnMajor, cutlass::epilogue::thread::ReLU, cutlass::half_t, float>;
    using Explicit = fusion::ScaledLinCombPerRowBiasEltActAmaxAux<
        cutlass::layout::ColumnMajor, cutlass::epilogue::thread::ReLU, cutlass::half_t, float,
        cutlass::bfloat16_t, double>;
    static_assert(std::is_same_v<ScaledLinCombPerRowBiasEltActAmaxAux::ElementAmax, float>);
    static_assert(std::is_same_v<Explicit::ElementAmax, double>);
}
