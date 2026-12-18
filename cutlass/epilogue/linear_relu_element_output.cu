/* demo-meta
{
  "id": "cutlass.epilogue.linear_relu_element_output",
  "learned": false,
  "title": "LinearCombinationRelu::ElementOutput · 取得 ReLU 尾处理的输出类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationRelu::ElementOutput": "公开线性组合与 ReLU 完成后写入的元素类型."
  },
  "knowledge_points": [
    "选择 FP32 累加和计算, 检查尾处理的输出元素仍采用配置的 FP16."
  ],
  "prerequisites": [
    "cutlass.epilogue.linear_relu",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/epilogue/thread/linear_combination_relu.h>

int main() {
    using LinearCombinationRelu = cutlass::epilogue::thread::LinearCombinationRelu<
        cutlass::half_t, 4, float, float>;
    static_assert(std::is_same_v<LinearCombinationRelu::ElementOutput, cutlass::half_t>);
}
