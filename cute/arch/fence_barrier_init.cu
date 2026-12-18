/* demo-meta
{
  "id": "cute.arch.fence_barrier_init",
  "learned": false,
  "title": "fence_barrier_init - 发布屏障初始化",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "fence_barrier_init": "让屏障初始化对异步操作可见"
  },
  "knowledge_points": [
    "检查一个 warp 可发出初始化栅栏. 该操作本身不登记事务字节数."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;

__global__ void probe() {
    cutlass::arch::fence_barrier_init();
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
