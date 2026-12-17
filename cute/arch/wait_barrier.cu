/* demo-meta
{
  "id": "cute.arch.wait_barrier",
  "learned": false,
  "title": "wait_barrier · 等待指定奇偶相位完成",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "wait_barrier": "阻塞到共享内存屏障的指定奇偶相位完成"
  },
  "knowledge_points": [
    "分别等待 0 和 1 两个相位，每个 lane 断言邻居已经写入该相位的数据。"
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
        Barrier::arrive_and_expect_tx(&barrier, 0);
        cute::wait_barrier(barrier, phase);
        assert(values[(lane + 1) % 32] == 32 * phase + (lane + 1) % 32);
        __syncwarp();
    }
}

int main() {
    probe<<<1, 32>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
