/* demo-meta
{
  "id": "cute.tma.bulk_copy_g2s",
  "learned": false,
  "title": "SM90_BULK_COPY_G2S · 按字节传输连续的全局内存区间",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_BULK_COPY_G2S": "发出全局到共享内存的 bulk copy. 调用方用事务屏障登记预期字节数."
  },
  "knowledge_points": [
    "一个 warp 搬运 128 字节. 每个 lane 等待同一事务相位并检查自己的值."
  ],
  "prerequisites": [
    "cute.algorithm.copy",
    "cute.arch.transaction_barrier",
    "cute.arch.fence_barrier_init",
    "cute.arch.arrive_and_expect_tx"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

__global__ void inspect(int const* input) {
    alignas(16) __shared__ int shared[32];
    __shared__ uint64_t barrier;
    using B = cutlass::arch::ClusterTransactionBarrier;
    if (threadIdx.x == 0) {
        B::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
        B::arrive_and_expect_tx(&barrier, sizeof(shared));
        cute::SM90_BULK_COPY_G2S::copy(input, &barrier, shared, sizeof(shared));
    }
    __syncwarp();
    B::wait(&barrier, 0);
    assert(shared[threadIdx.x] == 3 * int(threadIdx.x) + 1);
}

int main() {
    int* input;
    auto result = cudaMallocManaged(&input, 32 * sizeof(int));
    assert(result == cudaSuccess);
    for (int i = 0; i < 32; ++i) input[i] = 3 * i + 1;
    inspect<<<1, 32>>>(input);
    result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
    result = cudaFree(input);
    assert(result == cudaSuccess);
}
