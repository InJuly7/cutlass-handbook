/* demo-meta
{
  "id": "cute.arch.transaction_barrier",
  "learned": false,
  "title": "ClusterTransactionBarrier · 到达计数和事务字节数",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ClusterTransactionBarrier": "按到达数和事务字节数跟踪完成状态"
  },
  "knowledge_points": [
    "只有线程 0 初始化并到达一次. 请求 0 个事务字节, 所有线程都可以等到第 0 相位结束."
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
    __shared__ uint64_t barrier;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    if (threadIdx.x == 0) {
        Barrier::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
        Barrier::arrive_and_expect_tx(&barrier, 0);
    }
    __syncthreads();
    Barrier::wait(&barrier, 0);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
