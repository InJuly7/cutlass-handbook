/* demo-meta
{
  "id": "cute.arch.float_e4m3",
  "learned": false,
  "title": "float_e4m3_t · FP8 元素宽度",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "float_e4m3_t": "用 4 位指数与 3 位尾数表示的八位浮点类型"
  },
  "knowledge_points": [
    "单个值占 1 字节, 128 个值占 128 字节."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/float8.h>

using namespace cute;

__global__ void probe() {
    static_assert(sizeof(cutlass::float_e4m3_t) == 1);
    cutlass::float_e4m3_t value(float(int(threadIdx.x) % 8));
    assert(float(value) == float(int(threadIdx.x) % 8));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
