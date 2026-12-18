/* demo-meta
{
  "id": "cute.arch.cpasync_barrier_arrive",
  "learned": false,
  "title": "cpasync_barrier_arrive · 把异步复制完成接到 mbarrier",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cpasync_barrier_arrive": "复制发起线程向屏障加上延迟到达, 等待该线程之前发出的异步复制."
  },
  "knowledge_points": [
    "用一个显式到达和每个 lane 的异步到达等待全 warp 的复制完成."
  ],
  "prerequisites": [
    "cute.arch.cp_async_load",
    "cute.arch.transaction_barrier",
    "cute.arch.arrive_and_expect_tx"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

__global__ void probe(int4 const* input) {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    __shared__ uint64_t barrier;
    __shared__ int4 shared[32];
    int i = threadIdx.x;
    if (i == 0) {
        Barrier::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();
    cute::SM80_CP_ASYNC_CACHEALWAYS<int4>::copy(input[i], shared[i]);
    cutlass::arch::cpasync_barrier_arrive(&barrier);
    __syncwarp();
    if (i == 0) Barrier::arrive_and_expect_tx(&barrier, 0);
    Barrier::wait(&barrier, 0);
    int next = (i + 1) % 32;
    assert(shared[next].x == next + 1 && shared[next].w == next + 4);
}

int main() {
    int4* input;
    auto result = cudaMallocManaged(&input, 32 * sizeof(int4));
    assert(result == cudaSuccess);
    for (int i = 0; i < 32; ++i) input[i] = make_int4(i+1,i+2,i+3,i+4);
    probe<<<1, 32>>>(input);
    result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
    result = cudaFree(input);
    assert(result == cudaSuccess);
}
