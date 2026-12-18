/* demo-meta
{
  "id": "cutlass.pipeline.cluster_barrier",
  "learned": false,
  "title": "ClusterBarrier · 按到达数完成一个相位",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ClusterBarrier": "屏障初始化后, 本相位收到足够的到达信号才能放行等待者."
  },
  "knowledge_points": [
    "32 个线程每人到达一次, 先后完成相位 0 和相位 1."
  ],
  "prerequisites": [
    "cute.arch.fence_barrier_init"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;

__global__ void probe() {
    using B = cutlass::arch::ClusterBarrier;
    __shared__ uint64_t flag;
    if (threadIdx.x == 0) {
        B::init(&flag, 32);
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();
    for (int phase = 0; phase < 2; ++phase) {
        B::arrive(&flag);
        B::wait(&flag, phase);
    }
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
