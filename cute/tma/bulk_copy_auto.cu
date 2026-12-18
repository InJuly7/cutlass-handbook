/* demo-meta
{
  "id": "cute.tma.bulk_copy_auto",
  "learned": false,
  "title": "SM90_BULK_COPY_AUTO · 根据张量地址空间选择 bulk copy 方向",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_BULK_COPY_AUTO": "根据张量地址空间选择 bulk copy 方向"
  },
  "knowledge_points": [
    "同一操作类型根据源和目的张量的地址空间切换方向, 以共同的连续布局选择传输宽度. 加载绑定事务屏障, 写回提交并等待 bulk group."
  ],
  "prerequisites": [
    "cute.tma.bulk_copy_g2s",
    "cute.tma.bulk_copy_s2g",
    "cute.arch.with",
    "cute.atom.copy_traits",
    "cute.tensor.make_smem_ptr",
    "cute.tensor.make_gmem_ptr",
    "cute.arch.arrive_and_expect_tx"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

__global__ void inspect(int const* input, int* output) {
    alignas(16) __shared__ int shared[32];
    __shared__ uint64_t barrier;
    using B = cutlass::arch::ClusterTransactionBarrier;
    auto shape = cute::make_layout(cute::_32{});
    auto source = cute::make_tensor(cute::make_gmem_ptr(input), shape);
    auto scratch = cute::make_tensor(cute::make_smem_ptr(shared), shape);
    auto destination = cute::make_tensor(cute::make_gmem_ptr(output), shape);
    cute::Copy_Traits<cute::SM90_BULK_COPY_AUTO> operation;
    if (threadIdx.x == 0) {
        B::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
        B::arrive_and_expect_tx(&barrier, sizeof(shared));
        cute::copy(operation.with(barrier), source, scratch);
    }
    __syncwarp();
    B::wait(&barrier, 0);
    assert(shared[threadIdx.x] == 3 * int(threadIdx.x) + 1);
    __syncwarp();
    if (threadIdx.x == 0) {
        cute::copy(operation, scratch, destination);
        cute::tma_store_arrive();
        cute::tma_store_wait<0>();
    }
}

int main() {
    int* input;
    auto result = cudaMallocManaged(&input, 32 * sizeof(int));
    assert(result == cudaSuccess);
    for (int i = 0; i < 32; ++i) input[i] = 3 * i + 1;
    int* output;
    result = cudaMallocManaged(&output, 32 * sizeof(int));
    assert(result == cudaSuccess);
    for (int i = 0; i < 32; ++i) output[i] = -1;
    inspect<<<1, 32>>>(input, output);
    result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
    for (int i = 0; i < 32; ++i) assert(output[i] == input[i]);
    result = cudaFree(output);
    assert(result == cudaSuccess);
    result = cudaFree(input);
    assert(result == cudaSuccess);
}
