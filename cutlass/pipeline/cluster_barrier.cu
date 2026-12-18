/* demo-meta
{
  "id": "cutlass.pipeline.cluster_barrier",
  "learned": false,
  "title": "组合 - 按到达数完成连续两个屏障相位",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "32 个线程每人到达一次, 先后完成相位 0 和相位 1."
  ],
  "prerequisites": [
    "cute.arch.cluster_barrier_wait"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;

__global__ void probe() {
    using B = cutlass::arch::ClusterBarrier;
    __shared__ uint64_t flag;
    if (threadIdx.x == 0) {
        B::init(&flag, 32);
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();
    for (int phase = 0; phase < 2; ++phase) {
        B::arrive(&flag);
        B::wait(&flag, phase);
    }
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
