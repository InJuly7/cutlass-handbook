/* demo-meta
{
  "id": "cutlass.pipeline.cluster_barrier_test_wait",
  "learned": false,
  "title": "ClusterBarrier::test_wait - 非阻塞查询屏障相位完成状态",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ClusterBarrier::test_wait": "非阻塞查询屏障相位完成状态"
  },
  "knowledge_points": [
    "一次到达之前查询返回未完成, 完成该相位后查询返回已完成."
  ],
  "prerequisites": [
    "cutlass.pipeline.cluster_barrier",
    "cutlass.pipeline.cluster_barrier_try_wait",
    "cute.arch.fence_barrier_init"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/arch/barrier.h>

__global__ void probe() {
    __shared__ uint64_t barrier;
    using B = cutlass::arch::ClusterBarrier;
    if (threadIdx.x == 0) {
        B::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
        assert(!cutlass::arch::ClusterBarrier::test_wait(&barrier, 0, true));
        B::arrive(&barrier);
    }
    __syncwarp();
    B::wait(&barrier, 0);
    assert(cutlass::arch::ClusterBarrier::test_wait(&barrier, 0, true));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
