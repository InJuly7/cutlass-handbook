/* demo-meta
{
  "id": "cutlass.numeric.float_e2m1_t",
  "learned": false,
  "title": "float_e2m1_t - 表示有符号的四位浮点输入",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "float_e2m1_t": "一个符号位, 两个指数位和一个尾数位, 可以表示最多 6 的有限数."
  },
  "knowledge_points": [
    "检查可精确表示的半步值, 以及正负输入超出范围时的饱和结果."
  ],
  "prerequisites": [
    "cutlass.numeric.sizeof_bits"
  ]
}
*/
#include <cassert>
#include <cutlass/numeric_types.h>

__global__ void probe() {
    using F = cutlass::float_e2m1_t;
    static_assert(cutlass::sizeof_bits<F>::value == 4);
    assert(float(F{0.5f}) == 0.5f);
    assert(float(F{-1.5f}) == -1.5f);
    assert(float(F{7.0f}) == 6.0f);
    assert(float(F{-7.0f}) == -6.0f);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
