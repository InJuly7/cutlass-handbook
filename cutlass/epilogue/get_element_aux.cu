/* demo-meta
{
  "id": "cutlass.epilogue.get_element_aux",
  "learned": false,
  "title": "get_element_aux_t · 查询融合操作的辅助输出元素类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "get_element_aux_t": "查询融合操作的辅助输出元素类型"
  },
  "knowledge_points": [
    "对普通线性组合返回 void. 带辅助输出的融合标签返回其配置的 BF16 类型."
  ],
  "prerequisites": [
    "cutlass.epilogue.scaled_lin_comb_row_bias_amax_aux"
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
    using Default = fusion::LinearCombination<float, float>;
    using Enabled = fusion::ScaledLinCombPerRowBiasEltActAmaxAux<
        cutlass::layout::ColumnMajor, cutlass::epilogue::thread::ReLU, float, float, cutlass::bfloat16_t>;
    static_assert(std::is_same_v<fusion::get_element_aux_t<Default>, void>);
    static_assert(std::is_same_v<fusion::get_element_aux_t<Enabled>, cutlass::bfloat16_t>);
}
