/* demo-meta
{
  "id": "cutlass.epilogue.linear_leaky_relu",
  "learned": false,
  "title": "LinearCombinationLeakyRelu · 在线性组合后保留负半轴斜率",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationLeakyRelu": "在线性组合后对负值乘以参数 leaky_alpha, 正值直接通过."
  },
  "knowledge_points": [
    "让线性组合生成 -4 和 4, 负半轴斜率设为 0.25, 检查最终值为 -1 和 4."
  ],
  "prerequisites": [
    "cutlass.epilogue.linear_relu"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/linear_combination_leaky_relu.h>

int main() {
    using OutputOp = cutlass::epilogue::thread::LinearCombinationLeakyRelu<float, 2, float, float>;
    OutputOp op(typename OutputOp::Params(2.f, 1.f, 0.25f));
    cutlass::Array<float, 2> accum{};
    accum[0] = -3.f;
    accum[1] = 1.f;
    cutlass::Array<float, 2> source{};
    source[0] = 2.f;
    source[1] = 2.f;
    auto out = op(accum, source);
    assert(out[0] == -1.f);
    assert(out[1] == 4.f);
}
