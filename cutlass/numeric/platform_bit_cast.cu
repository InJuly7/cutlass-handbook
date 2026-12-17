/* demo-meta
{
  "id": "cutlass.numeric.platform_bit_cast",
  "learned": false,
  "title": "cutlass::platform::bit_cast · 按同位宽类型解释存储位",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::platform::bit_cast": "以目标类型解释同等宽度的输入位. 此处展示 CUDA 设备端使用方式."
  },
  "knowledge_points": [
    "在设备上取得 1.0f 的 IEEE 754 位模式，再按 float 解释后得到 1.0f."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cstdint>
#include <cutlass/platform/platform.h>

__global__ void convert(uint32_t* bits, float* value) {
    if (threadIdx.x != 0) return;
    *bits = cutlass::platform::bit_cast<uint32_t>(1.0f);
    *value = cutlass::platform::bit_cast<float>(*bits);
}

int main() {
    uint32_t* bits;
    float* value;
    auto result = cudaMallocManaged(&bits, sizeof(*bits));
    assert(result == cudaSuccess);
    result = cudaMallocManaged(&value, sizeof(*value));
    assert(result == cudaSuccess);
    convert<<<1, 32>>>(bits, value);
    result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
    assert(*bits == 0x3f800000u && *value == 1.0f);
    result = cudaFree(bits);
    assert(result == cudaSuccess);
    result = cudaFree(value);
    assert(result == cudaSuccess);
}
