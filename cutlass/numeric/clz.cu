/* demo-meta
{
  "id": "cutlass.numeric.clz",
  "learned": false,
  "title": "cutlass::clz · 计算整数二进制的前导零",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::clz": "计算整数二进制的前导零"
  },
  "knowledge_points": [
    "32 位无符号整数 8 有 28 个前导零。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cstdint>
#include <cutlass/fast_math.h>
__global__ void probe() {
    assert(cutlass::clz(uint32_t(8)) == 28);
    assert(cutlass::clz(uint32_t(0x80000000u)) == 0);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
