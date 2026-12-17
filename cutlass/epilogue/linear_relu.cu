/* demo-meta
{
  "id": "cutlass.epilogue.linear_relu",
  "learned": false,
  "title": "LinearCombinationRelu · 在线性组合后应用阈值",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationRelu": "将 alpha×累加值和 beta×源值相加, 对结果应用 ReLu."
  },
  "knowledge_points": [
    "两元素的线性组合分别是 -2 和 8. 阈值为 0, 最终得到 0 和 8."
  ],
  "prerequisites": [
    "cutlass.epilogue.relu",
    "cutlass.numeric.array"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/linear_combination_relu.h>

using namespace cute;

int main() {
    using Op = cutlass::epilogue::thread::LinearCombinationRelu<float, 2, float, float>;
    Op op(typename Op::Params(2.f, 1.f, 0.f));
    cutlass::Array<float, 2> acc, src;
    acc[0] = -2.f;
    acc[1] = 3.f;
    src[0] = src[1] = 2.f;
    auto out = op(acc, src);
    assert(out[0] == 0.f && out[1] == 8.f);
}
