/* demo-meta
{
  "id": "cute.arch.complete_transaction",
  "learned": false,
  "title": "complete_transaction - 扣减屏障等待的事务字节数",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "complete_transaction": "在模拟异步传输完成时显式扣减 ClusterTransactionBarrier 的待完成字节数; 事务结束和到达计数共同推进相位."
  },
  "knowledge_points": [
    "一个 warp 协作, lane 0 先填充一个共享值, 再分两次完成 8 字节, 所有 lane 等待后检查该值."
  ],
  "prerequisites": [
    "cute.arch.transaction_barrier",
    "cute.arch.arrive_and_expect_tx"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

__global__ void probe() {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    __shared__ uint64_t barrier;
    __shared__ int value;
    if (threadIdx.x == 0) {
        Barrier::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
        Barrier::arrive_and_expect_tx(&barrier, 8);
        value = 41;
        Barrier::complete_transaction(&barrier, 0, 4);
        Barrier::complete_transaction(&barrier, 0, 4);
    }
    __syncwarp();
    Barrier::wait(&barrier, 0);
    assert(value == 41);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
