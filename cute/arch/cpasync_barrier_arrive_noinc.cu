/* demo-meta
{
  "id": "cute.arch.cpasync_barrier_arrive_noinc",
  "learned": false,
  "title": "cpasync_barrier_arrive_noinc · 用已登记的到达等待异步复制",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cpasync_barrier_arrive_noinc": "完成事件消耗已登记的到达计数."
  },
  "knowledge_points": [
    "用 32 个已登记的到达等待整个 warp 的异步复制完成."
  ],
  "prerequisites": [
    "cute.arch.cp_async_load",
    "cute.arch.transaction_barrier",
    "cute.arch.cpasync_barrier_arrive"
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
        Barrier::init(&barrier, 32);
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();
    cute::SM80_CP_ASYNC_CACHEALWAYS<int4>::copy(input[i], shared[i]);
    cutlass::arch::cpasync_barrier_arrive_noinc(&barrier);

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
