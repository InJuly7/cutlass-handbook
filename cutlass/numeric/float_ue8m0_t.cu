/* demo-meta
{
  "id": "cutlass.numeric.float_ue8m0_t",
  "learned": false,
  "title": "float_ue8m0_t - 用八位指数表示正的缩放因子",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "float_ue8m0_t": "UE8M0 没有符号位和尾数位, 精确表示二的幂, 适用于块缩放因子."
  },
  "knowledge_points": [
    "检查 1/2, 1 和 8 的往返转换及逻辑存储位宽."
  ],
  "prerequisites": [
    "cutlass.numeric.sizeof_bits"
  ]
}
*/
#include <cassert>
#include <cutlass/numeric_types.h>

__global__ void probe() {
    using F = cutlass::float_ue8m0_t;
    static_assert(cutlass::sizeof_bits<F>::value == 8);
    assert(float(F{0.5f}) == 0.5f);
    assert(float(F{1.0f}) == 1.0f);
    assert(float(F{8.0f}) == 8.0f);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
