/* demo-meta
{
  "id": "cutlass.pipeline.global_barrier_wait_eq",
  "learned": false,
  "title": "GenericBarrier::wait_eq · 等待计数达到指定值并保留计数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GenericBarrier::wait_eq": "等待计数达到指定值并保留计数"
  },
  "knowledge_points": [
    "一个 warp 将第二个计数从 3 加到 5。连续两次等待 5，核对全部线程读到 5，且第一个计数始终为 7。"
  ],
  "prerequisites": [
    "cutlass.pipeline.generic_warp_barrier"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/barrier.h>

using GenericBarrier = cutlass::GenericBarrier<cutlass::detail::SyncwarpSync>;

__global__ void check(int* flags, int* results) {
    int lane = threadIdx.x;
    GenericBarrier::arrive_inc(flags, lane, 1, 2);
    GenericBarrier::wait_eq(flags, lane, 1, 5);
    results[lane] = flags[1];
    GenericBarrier::wait_eq(flags, lane, 1, 5);
    results[lane + 32] = flags[1];
}

int main() {
    int* flags;
    int* results;
    auto status = cudaMallocManaged(&flags, 2 * sizeof(int));
    assert(status == cudaSuccess);
    status = cudaMallocManaged(&results, 64 * sizeof(int));
    assert(status == cudaSuccess);
    flags[0] = 7;
    flags[1] = 3;
    check<<<1, 32>>>(flags, results);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(flags[0] == 7 && flags[1] == 5);
    for (int i = 0; i < 64; ++i) assert(results[i] == 5);
    status = cudaFree(results);
    assert(status == cudaSuccess);
    status = cudaFree(flags);
    assert(status == cudaSuccess);
}
