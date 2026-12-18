/* demo-meta
{
  "id": "cutlass.pipeline.generic_barrier_arrive_inc",
  "learned": false,
  "title": "GenericBarrier::arrive_inc - 递增全局计数以发布数据",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GenericBarrier::arrive_inc": "指定计数位置和增量, 组内同步后由 leader 原子递增."
  },
  "knowledge_points": [
    "一个 warp 把编号 1 的标志从 3 增到 5, 其他编号不变."
  ],
  "prerequisites": [
    "cutlass.pipeline.generic_warp_barrier"
  ]
}
*/
#include <cassert>
#include <cutlass/barrier.h>

using GenericBarrier = cutlass::GenericBarrier<cutlass::detail::SyncwarpSync>;

__global__ void probe(int* flags) {
    GenericBarrier::arrive_inc(flags, threadIdx.x, 1, 2);
}

int main() {
    int* flags = nullptr;
    assert(cudaMallocManaged(&flags, 2 * sizeof(int)) == cudaSuccess);
    flags[0] = 7;
    flags[1] = 3;
    probe<<<1, 32>>>(flags);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(flags[0] == 7 && flags[1] == 5);
    assert(cudaFree(flags) == cudaSuccess);
}
