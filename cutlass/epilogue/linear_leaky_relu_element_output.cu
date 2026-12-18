/* demo-meta
{
  "id": "cutlass.epilogue.linear_leaky_relu_element_output",
  "learned": false,
  "title": "LinearCombinationLeakyRelu::ElementOutput · 取得 Leaky ReLU 尾处理输出类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationLeakyRelu::ElementOutput": "公开激活完成并转换后写入的元素类型."
  },
  "knowledge_points": [
    "检查两个生成阶段分别处理 64 和 32 个元素时, FP32 运算都以 FP16 写出."
  ],
  "prerequisites": [
    "cutlass.epilogue.linear_leaky_relu",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/linear_combination_leaky_relu.h>

template<int Count>
using Stage = cutlass::epilogue::thread::LinearCombinationLeakyRelu<cutlass::half_t, Count, float, float>;

int main() {
    using LinearCombinationLeakyRelu = Stage<64>;
    static_assert(std::is_same_v<LinearCombinationLeakyRelu::ElementOutput, cutlass::half_t>);
    static_assert(std::is_same_v<Stage<32>::ElementOutput, cutlass::half_t>);
}
