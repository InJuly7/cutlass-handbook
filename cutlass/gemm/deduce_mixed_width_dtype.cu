/* demo-meta
{
  "id": "cutlass.gemm.deduce_mixed_width_dtype",
  "learned": false,
  "title": "deduce_mixed_width_dtype_t · 提取操作数、尺度和零点类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "deduce_mixed_width_dtype_t": "按索引 0、1、2 分别读取混合输入配置中的操作数、尺度和零点类型。"
  },
  "knowledge_points": [
    "单个操作数类型只占第 0 项，第 1、2 项为 void。",
    "含尺度的二元组第 2 项为 void，含零点的三元组第 2 项保留零点类型。"
  ],
  "prerequisites": [
    "cutlass.numeric.int4",
    "cutlass.numeric.bf16",
    "cutlass.numeric.half_t",
    "cutlass.epilogue.tuple"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>

#include <cutlass/numeric_types.h>
#include <cutlass/detail/collective.hpp>

using cutlass::gemm::collective::detail::deduce_mixed_width_dtype_t;

int main() {
    using Quantized = cutlass::int4b_t;
    using Scale = cutlass::bfloat16_t;
    using Zero = cutlass::half_t;
    using Scaled = cute::tuple<Quantized, Scale>;
    using Shifted = cute::tuple<Quantized, Scale, Zero>;

    static_assert(std::is_same_v<deduce_mixed_width_dtype_t<0, Quantized>, Quantized>);
    static_assert(std::is_void_v<deduce_mixed_width_dtype_t<1, Quantized>>);
    static_assert(std::is_void_v<deduce_mixed_width_dtype_t<2, Quantized>>);
    static_assert(std::is_same_v<deduce_mixed_width_dtype_t<0, Scaled>, Quantized>);
    static_assert(std::is_same_v<deduce_mixed_width_dtype_t<1, Scaled>, Scale>);
    static_assert(std::is_void_v<deduce_mixed_width_dtype_t<2, Scaled>>);
    static_assert(std::is_same_v<deduce_mixed_width_dtype_t<2, Shifted>, Zero>);
}
