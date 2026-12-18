/* demo-meta
{
  "id": "cutlass.gemm.linear_combination_clamp",
  "learned": false,
  "title": "LinearCombinationClamp · 把线性尾处理结果限制在输出类型范围",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationClamp": "计算 alpha × accumulator + beta × source 后饱和到输出元素的数值上下界。"
  },
  "knowledge_points": [
    "在单 warp 上使用 INT4 输出核对八元素向量的正负越界饱和，以及非零 beta 时正常输出保持正确。"
  ],
  "prerequisites": [
    "cutlass.gemm.linear_combination",
    "cutlass.numeric.int4"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/epilogue/thread/linear_combination_clamp.h>

__global__ void verify() {
    using Output = cutlass::int4b_t;
    using Op = cutlass::epilogue::thread::LinearCombinationClamp<Output, 8, int, float>;
    const Op apply(typename Op::Params{2.f, 3.f});
    const Op::FragmentAccumulator accum{{100, -100, 2, -3, 1, -1, 5, -5}};
    Op::FragmentOutput source{};
    const int source_values[]{1, -1, 0, 1, 1, -1, -1, 1};
    const int expected[]{7, -8, 4, -3, 5, -5, 7, -7};
    for (int i = 0; i < 8; ++i)
        source[i] = Output(source_values[i]);
    const auto result = apply(accum, source);
    for (int i = 0; i < 8; ++i)
        assert(int(Output(result[i])) == expected[i]);
}

int main() {
    verify<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
