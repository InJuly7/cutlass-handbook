/* demo-meta
{
  "id": "cute.arch.cutlass_cp_async_wait",
  "learned": false,
  "title": "cutlass::arch::cp_async_wait · 等待本线程的异步复制组",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::arch::cp_async_wait": "零参数的模板特化等待全部复制. 正参数允许保留指定数量的最新组."
  },
  "knowledge_points": [
    "一个 warp 每个 lane 发出一次向量复制, 等待后核对共享内存数据."
  ],
  "prerequisites": [
    "cute.arch.cp_async_load",
    "cute.arch.cutlass_cp_async_fence"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/memory_sm80.h>

__global__ void probe(int4 const* input) {
    __shared__ int4 shared[32];
    int lane = threadIdx.x;
    cute::SM80_CP_ASYNC_CACHEALWAYS<int4>::copy(input[lane], shared[lane]);
    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<0>();
    assert(shared[lane].x == lane + 1 && shared[lane].w == lane + 4);
}

int main() {
    int4* values;
    auto result = cudaMallocManaged(&values, 32 * sizeof(int4));
    assert(result == cudaSuccess);
    for (int i = 0; i < 32; ++i) values[i] = make_int4(i+1,i+2,i+3,i+4);
    probe<<<1, 32>>>(values);
    result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
    result = cudaFree(values);
    assert(result == cudaSuccess);
}
