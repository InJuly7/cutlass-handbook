/* demo-meta
{
  "id": "cutlass.layout.fast_divmod_u64_pow2",
  "learned": false,
  "title": "FastDivmodU64Pow2 · 以移位和掩码计算 2 的幂除法",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FastDivmodU64Pow2": "以移位和掩码计算 2 的幂除法"
  },
  "knowledge_points": [
    "在主机以除数 16 构造对象，一个 warp 按线程处理不同的 64 位整数，逐项与除法和取模对照。"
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
#include <cutlass/fast_math.h>

__global__ void verify(cutlass::FastDivmodU64Pow2 by_constant) {
    const uint64_t v=(uint64_t(1)<<55)+17*threadIdx.x+13;
    uint64_t q,r;
    by_constant(q,r,v);
    assert(q==v/16 && r==v%16);
}

int main() {
    cutlass::FastDivmodU64Pow2 split(16);
    verify<<<1,32>>>(split);
    auto status=cudaDeviceSynchronize();
    assert(status==cudaSuccess);
}
