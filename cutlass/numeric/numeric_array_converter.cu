/* demo-meta
{
  "id": "cutlass.numeric.numeric_array_converter",
  "learned": false,
  "title": "NumericArrayConverter - 批量转换元素类型",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "NumericArrayConverter": "将固定数量的源元素转换为指定目标类型"
  },
  "knowledge_points": [
    "4 个 float 转换成 4 个 half_t, 这些四分之一的倍数可精确表示."
  ],
  "prerequisites": [
    "cutlass.numeric.array",
    "cutlass.numeric.half_t"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/numeric_conversion.h>

using namespace cute;

__global__ void probe() {
    cutlass::Array<float, 4> src;
    for (int i = 0; i < 4; ++i) src[i] = 0.25f * (i + int(threadIdx.x));
    cutlass::NumericArrayConverter<cutlass::half_t, float, 4> convert;
    auto dst = convert(src);
    for (int i = 0; i < 4; ++i) assert(float(dst[i]) == src[i]);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
