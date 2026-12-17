/* demo-meta
{
  "id": "cute.arch.arrive_barrier",
  "learned": false,
  "title": "arrive_barrier · 报告一次线程到达",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "arrive_barrier": "将当前相位的待到达计数减一"
  },
  "knowledge_points": [
    "每个 lane 用原始屏障接口各到达一次，连续完成两个相位。"
  ],
  "prerequisites": [
    "cute.arch.fence_barrier_init",
    "cute.arch.transaction_barrier"
  ]
}
*/
#include <cassert>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cutlass/arch/barrier.h>

__global__ void probe() {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    __shared__ uint64_t barrier;
    __shared__ int values[32];
    const unsigned lane = threadIdx.x;
    if (lane == 0) {
        Barrier::init(&barrier, 32);
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();
    for (int phase = 0; phase < 2; ++phase) {
        values[lane] = 32 * phase + lane;
        cute::arrive_barrier(barrier);
        Barrier::wait(&barrier, phase);
        assert(values[(lane + 1) % 32] == 32 * phase + (lane + 1) % 32);
        __syncwarp();
    }
}

int main() {
    probe<<<1, 32>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
