/* demo-meta
{
  "id": "cutlass.epilogue.lin_comb_row_bias_activation_fn",
  "learned": false,
  "title": "LinCombPerRowBiasEltAct::ActivationFn · 取得按行偏置尾处理的激活函数类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinCombPerRowBiasEltAct::ActivationFn": "用尾处理计算类型实例化激活函数模板."
  },
  "knowledge_points": [
    "让计算采用 float、输出采用 half, 验证 ReLU 仍以 float 实例化.",
    "换用恒等函数, 验证叠加缩放与 amax 的派生标签保留该激活类型."
  ],
  "prerequisites": [
    "cutlass.epilogue.lin_comb_per_row_bias_elt_act",
    "cutlass.epilogue.scaled_lin_comb_row_bias_amax_aux",
    "cutlass.numeric.identity_activation"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

namespace fusion = cutlass::epilogue::fusion;

int main() {
    using LinCombPerRowBiasEltAct = fusion::LinCombPerRowBiasEltAct<
        cutlass::epilogue::thread::ReLU, cutlass::half_t, float>;
    using WithAmax = fusion::ScaledLinCombPerRowBiasEltActAmaxAux<
        cutlass::layout::ColumnMajor, cutlass::epilogue::thread::Identity, cutlass::half_t, float>;
    static_assert(std::is_same_v<LinCombPerRowBiasEltAct::ActivationFn, cutlass::epilogue::thread::ReLU<float>>);
    static_assert(std::is_same_v<WithAmax::ActivationFn, cutlass::epilogue::thread::Identity<float>>);
}
