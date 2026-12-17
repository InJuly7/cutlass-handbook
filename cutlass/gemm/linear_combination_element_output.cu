/* demo-meta
{
  "id": "cutlass.gemm.linear_combination_element_output",
  "learned": false,
  "title": "LinearCombination::ElementOutput · 确认输出片段的存储类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombination::ElementOutput": "确认输出片段的存储类型"
  },
  "knowledge_points": [
    "用 FP32 累加值计算缩放结果，检查返回片段的元素已转换为 FP16。"
  ],
  "prerequisites": [
    "cutlass.gemm.linear_combination"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/epilogue/thread/linear_combination.h>

using LinearCombination = cutlass::epilogue::thread::LinearCombination<cutlass::half_t, 1, float, float>;

int main() {
    using Output = LinearCombination::ElementOutput;
    static_assert(std::is_same_v<Output, cutlass::half_t>);
    LinearCombination scale(LinearCombination::Params(0.5f, 0.f));
    LinearCombination::FragmentAccumulator accumulator{};
    accumulator[0] = 7.f;
    auto fragment = scale(accumulator);
    static_assert(std::is_same_v<decltype(fragment)::Element, Output>);
    assert(float(fragment[0]) == 3.5f);
}
