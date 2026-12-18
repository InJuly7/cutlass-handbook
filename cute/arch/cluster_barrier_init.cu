/* demo-meta
{
  "id": "cute.arch.cluster_barrier_init",
  "learned": false,
  "title": "ClusterBarrier::init - 初始化到达计数",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ClusterBarrier::init": "在共享内存初始化屏障, 并指定每轮预期的到达次数."
  },
  "knowledge_points": [
    "线程 0 初始化一个期待 32 次到达的屏障, 发布初始化供其他线程使用."
  ],
  "prerequisites": [
    "cute.arch.cluster_barrier_type",
    "cute.arch.fence_barrier_init"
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
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
