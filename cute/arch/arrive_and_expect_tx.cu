/* demo-meta
{
  "id": "cute.arch.arrive_and_expect_tx",
  "learned": false,
  "title": "ClusterTransactionBarrier::arrive_and_expect_tx - 到达并登记事务字节数",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ClusterTransactionBarrier::arrive_and_expect_tx": "登记一次到达并增加本轮等待的事务字节数."
  },
  "knowledge_points": [
    "登记零字节事务后, 只有到达计数决定相位何时完成. 非零事务由后面的 complete_transaction 和 TMA 实验验证."
  ],
  "prerequisites": [
    "cute.arch.transaction_barrier"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;

__global__ void probe() {
    __shared__ uint64_t barrier;
    using ClusterTransactionBarrier = cutlass::arch::ClusterTransactionBarrier;
    if (threadIdx.x == 0) {
        ClusterTransactionBarrier::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
        ClusterTransactionBarrier::arrive_and_expect_tx(&barrier, 0);
    }
    __syncthreads();
    ClusterTransactionBarrier::wait(&barrier, 0);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
