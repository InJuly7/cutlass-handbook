/* demo-meta
{
  "id": "cutlass.epilogue.linear_generic",
  "learned": false,
  "title": "LinearCombinationGeneric · 为线性组合选择通用激活",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationGeneric": "将激活函数模板应用于缩放后的累加值和源值."
  },
  "knowledge_points": [
    "使用恒等激活核对两个线性组合的结果, 保留负值与正值."
  ],
  "prerequisites": [
    "cutlass.epilogue.linear_relu",
    "cutlass.numeric.identity_activation"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/epilogue/thread/linear_combination_generic.h>

int main() {
    using Op = cutlass::epilogue::thread::LinearCombinationGeneric<
        cutlass::epilogue::thread::Identity, float, 2>;
    Op::FragmentAccumulator acc{};
    Op::FragmentSource source{};
    acc[0] = -3.f;
    acc[1] = 2.f;
    source[0] = source[1] = 1.f;
    Op op(Op::Params(2.f, 1.f));
    auto out = op(acc, source);
    assert(out[0] == -5.f && out[1] == 5.f);
}
