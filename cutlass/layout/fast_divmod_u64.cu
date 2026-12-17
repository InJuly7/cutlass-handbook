/* demo-meta
{
  "id": "cutlass.layout.fast_divmod_u64",
  "learned": false,
  "title": "FastDivmodU64 · 预计算任意正除数的 64 位商和余数",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FastDivmodU64": "预计算任意正除数的 64 位商和余数"
  },
  "knowledge_points": [
    "在主机以除数 7 构造对象，一个 warp 按线程处理不同的 64 位整数，逐项与除法和取模对照。"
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

__global__ void verify(cutlass::FastDivmodU64 by_constant) {
    const uint64_t v=(uint64_t(1)<<55)+17*threadIdx.x+13;
    uint64_t q,r;
    by_constant(q,r,v);
    assert(q==v/7 && r==v%7);
}

int main() {
    cutlass::FastDivmodU64 split(7);
    verify<<<1,32>>>(split);
    auto status=cudaDeviceSynchronize();
    assert(status==cudaSuccess);
}
