/* demo-meta
{
  "id": "cutlass.gemm.linear_combination_element_compute",
  "learned": false,
  "title": "LinearCombination::ElementCompute · 读取缩放与加法使用的精度",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombination::ElementCompute": "读取缩放与加法使用的精度"
  },
  "knowledge_points": [
    "先用 FP32 保留 1 + 1/4096，再与 FP16 的旧输出 −1 相加。最终写入 FP16 的结果保留了 1/4096。"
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
    using Compute = LinearCombination::ElementCompute;
    const Compute alpha = 1.f + 1.f / 4096;
    LinearCombination::Params scaling(alpha, 1.f);
    static_assert(std::is_same_v<decltype(scaling.alpha), Compute>);
    LinearCombination combine(scaling);
    LinearCombination::FragmentAccumulator accumulator{};
    LinearCombination::FragmentSource previous{};
    accumulator[0] = 1.f;
    previous[0] = cutlass::half_t(-1.f);
    assert(float(combine(accumulator, previous)[0]) == 1.f / 4096);
}
