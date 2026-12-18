/* demo-meta
{
  "id": "cutlass.pipeline.cluster_barrier_try_wait",
  "learned": false,
  "title": "ClusterBarrier::try_wait - 探测共享屏障的相位是否已结束",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ClusterBarrier::try_wait": "对给定相位发起一次带有限等待的探测并返回是否完成."
  },
  "knowledge_points": [
    "检查同一个屏障在唯一一次到达之前和之后返回不同结果."
  ],
  "prerequisites": [
    "cutlass.pipeline.cluster_barrier",
    "cute.arch.fence_barrier_init"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

__global__ void inspect() {
    __shared__ uint64_t barrier;
    using B = cutlass::arch::ClusterBarrier;
    if (threadIdx.x == 0) {
        B::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
        assert(!cutlass::arch::ClusterBarrier::try_wait(&barrier, 0));
        B::arrive(&barrier);
    }
    __syncwarp();
    B::wait(&barrier, 0);
    assert(cutlass::arch::ClusterBarrier::try_wait(&barrier, 0));
}

int main() {
    inspect<<<1, 32>>>();
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
