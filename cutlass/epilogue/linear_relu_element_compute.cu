/* demo-meta
{
  "id": "cutlass.epilogue.linear_relu_element_compute",
  "learned": false,
  "title": "LinearCombinationRelu::ElementCompute · 取得 ReLU 尾处理计算类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationRelu::ElementCompute": "公开线性组合和阈值比较的计算元素类型."
  },
  "knowledge_points": [
    "将 FP16 输出、FP32 累加与两种计算类型组合, 验证缩放和阈值由计算类型决定."
  ],
  "prerequisites": [
    "cutlass.epilogue.linear_relu",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/linear_combination_relu.h>

using F16 = cutlass::half_t;
template<class Compute>
using OutputOp = cutlass::epilogue::thread::LinearCombinationRelu<F16, 4, float, Compute>;

int main() {
    using LinearCombinationRelu = OutputOp<float>;
    static_assert(std::is_same_v<LinearCombinationRelu::ElementCompute, float>);
    static_assert(std::is_same_v<OutputOp<F16>::ElementCompute, F16>);
}
