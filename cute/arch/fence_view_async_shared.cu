/* demo-meta
{
  "id": "cute.arch.fence_view_async_shared",
  "learned": false,
  "title": "fence_view_async_shared - 共享内存的异步可见性",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "fence_view_async_shared": "在普通共享内存访问和异步访问之间建立可见性顺序"
  },
  "knowledge_points": [
    "普通写入后发出栅栏. 这里只检查指令可执行, 跨访问方式的复制另用组合实验验证."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;

__global__ void probe() {
    __shared__ int values[32];
    values[threadIdx.x] = threadIdx.x;
    cutlass::arch::fence_view_async_shared();
    assert(values[threadIdx.x] == threadIdx.x);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
