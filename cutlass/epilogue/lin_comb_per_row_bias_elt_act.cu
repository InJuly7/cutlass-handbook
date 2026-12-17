/* demo-meta
{
  "id": "cutlass.epilogue.lin_comb_per_row_bias_elt_act",
  "learned": false,
  "title": "LinCombPerRowBiasEltAct · 为按行偏置的融合线性组合接入激活",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinCombPerRowBiasEltAct": "描述线性组合加按行偏置后执行激活的融合操作."
  },
  "knowledge_points": [
    "选用 ReLU, 验证操作描述同时支持读取 C、按行偏置和逐元素激活."
  ],
  "prerequisites": [
    "cutlass.epilogue.lin_comb_elt_act",
    "cutlass.epilogue.lin_comb_per_row_bias"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

namespace fusion = cutlass::epilogue::fusion;

int main() {
    using Op = fusion::LinCombPerRowBiasEltAct<cutlass::epilogue::thread::ReLU, float, float>;
    static_assert(Op::IsSourceSupported && Op::IsPerRowBiasSupported && Op::IsEltActSupported);
}
