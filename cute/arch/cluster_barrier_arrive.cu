/* demo-meta
{
  "id": "cute.arch.cluster_barrier_arrive",
  "learned": false,
  "title": "ClusterBarrier::arrive - 登记一次到达",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ClusterBarrier::arrive": "对当前相位登记一次到达. 达到初始化计数后, 相位推进."
  },
  "knowledge_points": [
    "32 个线程分别登记一次到达, 满足初始化的到达数."
  ],
  "prerequisites": [
    "cute.arch.cluster_barrier_init"
  ]
}
*/
#include <cassert>
#include <cutlass/arch/barrier.h>
#include <type_traits>

__global__ void probe() {
    using ClusterBarrier = cutlass::arch::ClusterBarrier;
    __shared__ uint64_t flag;
    if (threadIdx.x == 0) {
        ClusterBarrier::init(&flag, 32);
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();
    ClusterBarrier::arrive(&flag);
    __syncwarp();
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
