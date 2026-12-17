/* demo-meta
{
  "id": "cute.arch.initialize_barrier",
  "learned": false,
  "title": "initialize_barrier · 初始化原始共享内存屏障",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "initialize_barrier": "以指定到达数初始化一个 64 位共享内存屏障"
  },
  "knowledge_points": [
    "到达数设为 32，每个 lane 上报一次，连续两个相位都完成并读回邻居写入的值。"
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
        cute::initialize_barrier(barrier, 32);
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();
    for (int phase = 0; phase < 2; ++phase) {
        values[lane] = 32 * phase + lane;
        Barrier::arrive_and_expect_tx(&barrier, 0);
        Barrier::wait(&barrier, phase);
        assert(values[(lane + 1) % 32] == 32 * phase + (lane + 1) % 32);
        __syncwarp();
    }
}

int main() {
    probe<<<1, 32>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
