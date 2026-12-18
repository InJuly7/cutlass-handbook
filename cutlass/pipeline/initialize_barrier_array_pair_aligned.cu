/* demo-meta
{
  "id": "cutlass.pipeline.initialize_barrier_array_pair_aligned",
  "learned": false,
  "title": "initialize_barrier_array_pair_aligned - 批量初始化每个流水线槽的成对屏障",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "initialize_barrier_array_pair_aligned": "批量初始化每个流水线槽的成对屏障"
  },
  "knowledge_points": [
    "两个槽位的 full/empty 屏障各需一次到达; 单 warp 逐个完成事务后等待对应相位."
  ],
  "prerequisites": [
    "cutlass.pipeline.cluster_barrier",
    "cute.arch.transaction_barrier",
    "cutlass.pipeline.elect",
    "cute.arch.fence_barrier_init",
    "cute.arch.arrive_and_expect_tx"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
__global__ void probe() {
    using Full = cutlass::arch::ClusterTransactionBarrier;
    using Empty = cutlass::arch::ClusterBarrier;
    __shared__ uint64_t full[2], empty[2];
    cutlass::arch::detail::initialize_barrier_array_pair_aligned<Full, Empty, 2>(full, empty, 1, 1);
    cutlass::arch::fence_barrier_init();
    __syncthreads();
    for (int i = 0; i < 2; ++i) {
        if (threadIdx.x == 0) {
            Full::arrive_and_expect_tx(&full[i], 0);
            Empty::arrive(&empty[i]);
        }
        Full::wait(&full[i], 0);
        Empty::wait(&empty[i], 0);
    }
}
int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
