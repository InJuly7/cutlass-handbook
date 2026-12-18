/* demo-meta
{
  "id": "cutlass.numeric.bf16",
  "learned": false,
  "title": "bfloat16_t · 浮点元素的存储宽度",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "bfloat16_t": "保留 8 位指数的 16 位浮点类型。"
  },
  "knowledge_points": [
    "数值 1.5 可以精确表示. 分别验证字节数和转换后的值."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>

using namespace cute;

__global__ void probe() {
    cutlass::bfloat16_t value(1.5f);
    static_assert(sizeof(value) == 2);
    assert(float(value) == 1.5f);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
