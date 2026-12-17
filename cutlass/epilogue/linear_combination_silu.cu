/* demo-meta
{
  "id": "cutlass.epilogue.linear_combination_silu",
  "learned": false,
  "title": "LinearCombinationSilu · 对线性组合应用 SiLU 激活",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationSilu": "先计算 alpha 乘累加片段加 beta 乘源片段, 再逐元素应用 SiLU."
  },
  "knowledge_points": [
    "同一向量同时包含负、零、正的线性组合结果. 用独立的 sigmoid 表达式核对每项输出."
  ],
  "prerequisites": [
    "cutlass.epilogue.silu",
    "cutlass.numeric.array"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <cutlass/epilogue/thread/linear_combination_silu.h>

__global__ void verify() {
    using Op = cutlass::epilogue::thread::LinearCombinationSilu<float, 4, float, float>;
    Op act(typename Op::Params{2.f, 0.5f});
    Op::FragmentAccumulator accum;
    Op::FragmentOutput source;
    for (int i = 0; i < 4; ++i) {
        accum[i] = float(i) - 2.f;
        source[i] = 4.f;
    }
    auto output = act(accum, source);
    for (int i = 0; i < 4; ++i) {
        float x = 2.f * accum[i] + 0.5f * source[i];
        assert(fabsf(output[i] - x / (1.f + expf(-x))) < 1e-6f);
    }
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
