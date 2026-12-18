/* demo-meta
{
  "id": "cutlass.epilogue.linear_generic_element_compute",
  "learned": false,
  "title": "LinearCombinationGeneric::ElementCompute · 取得通用激活尾处理的计算类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationGeneric::ElementCompute": "公开缩放与激活运算使用的元素类型."
  },
  "knowledge_points": [
    "固定 FP16 输出和 FP32 累加, 切换 FP16 与 FP32 计算, 核对通用算子和 SiLU 别名暴露的类型."
  ],
  "prerequisites": [
    "cutlass.epilogue.linear_generic",
    "cutlass.epilogue.linear_combination_silu",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/epilogue/thread/linear_combination_generic.h>
#include <cutlass/epilogue/thread/linear_combination_silu.h>

int main() {
    using F16 = cutlass::half_t;
    using LinearCombinationGeneric = cutlass::epilogue::thread::LinearCombinationGeneric<
        cutlass::epilogue::thread::Identity, F16, 2, float, float>;
    using Silu = cutlass::epilogue::thread::LinearCombinationSilu<F16, 2, float, F16>;
    static_assert(std::is_same_v<LinearCombinationGeneric::ElementCompute, float>);
    static_assert(std::is_same_v<Silu::ElementCompute, F16>);
}
