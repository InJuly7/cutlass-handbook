/* demo-meta
{
  "id": "cute.arch.set_barrier_transaction_bytes",
  "learned": false,
  "title": "set_barrier_transaction_bytes · 增加待完成字节数并报告到达",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "set_barrier_transaction_bytes": "以字节数登记异步事务，同时报告一次到达"
  },
  "knowledge_points": [
    "每个相位登记并完成 4 字节，等待结束后由整个 warp 核对共享数据。"
  ],
  "prerequisites": [
    "cute.arch.fence_barrier_init",
    "cute.arch.transaction_barrier",
    "cute.arch.complete_transaction"
  ]
}
*/
#include <cassert>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cutlass/arch/barrier.h>

__global__ void probe() {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    __shared__ uint64_t barrier;
    __shared__ int payload;
    if (threadIdx.x == 0) {
        Barrier::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();
    for (int phase = 0; phase < 2; ++phase) {
        if (threadIdx.x == 0) {
            cute::set_barrier_transaction_bytes(barrier, sizeof(payload));
            payload = 41 + phase;
            Barrier::complete_transaction(&barrier, 0, sizeof(payload));
        }
        __syncwarp();
        Barrier::wait(&barrier, phase);
        assert(payload == 41 + phase);
        __syncwarp();
    }
}

int main() {
    probe<<<1, 32>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
