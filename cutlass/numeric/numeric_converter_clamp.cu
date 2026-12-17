/* demo-meta
{
  "id": "cutlass.numeric.numeric_converter_clamp",
  "learned": false,
  "title": "NumericConverterClamp · 转换前将数值限制到目标类型的值域",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "NumericConverterClamp": "转换前将数值限制到目标类型的值域"
  },
  "knowledge_points": [
    "将 int32 转为 int8，验证 −200 与 200 分别饱和到 −128 与 127，范围内的值保持一致。"
  ],
  "prerequisites": [],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/numeric_conversion.h>

__global__ void verify() {
    cutlass::NumericConverterClamp<int8_t,int32_t> to_i8;
    assert(int(to_i8(-200))==-128);
    assert(int(to_i8(200))==127);
    assert(int(to_i8(-17))==-17);
}

int main() {
    verify<<<1,32>>>();
    auto status=cudaDeviceSynchronize();
    assert(status==cudaSuccess);
}
