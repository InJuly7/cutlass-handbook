/* demo-meta
{
  "id": "cutlass.numeric.fp8_e5m2",
  "learned": false,
  "title": "float_e5m2_t · 浮点元素的存储宽度",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "float_e5m2_t": "使用 5 位指数和 2 位尾数的八位浮点类型。"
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
    cutlass::float_e5m2_t value(1.5f);
    static_assert(sizeof(value) == 1);
    assert(float(value) == 1.5f);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
