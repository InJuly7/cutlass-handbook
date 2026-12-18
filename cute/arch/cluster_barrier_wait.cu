/* demo-meta
{
  "id": "cute.arch.cluster_barrier_wait",
  "learned": false,
  "title": "ClusterBarrier::wait - 等待指定相位结束",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ClusterBarrier::wait": "等待当前指定的相位完成."
  },
  "knowledge_points": [
    "每一轮各线程先写入并到达, 等待后核对邻居的值, 两轮使用相反相位."
  ],
  "prerequisites": [
    "cute.arch.cluster_barrier_arrive"
  ]
}
*/
#include <cassert>
#include <cutlass/arch/barrier.h>
#include <type_traits>

__global__ void probe() {
    using ClusterBarrier = cutlass::arch::ClusterBarrier;
    __shared__ uint64_t flag;
    __shared__ int values[32];
    int lane = threadIdx.x;
    if (lane == 0) {
        ClusterBarrier::init(&flag, 32);
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();
    for (int phase = 0; phase < 2; ++phase) {
        values[lane] = phase * 32 + lane;
        ClusterBarrier::arrive(&flag);
        ClusterBarrier::wait(&flag, phase);
        assert(values[lane ^ 1] == phase * 32 + (lane ^ 1));
        __syncwarp();
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
