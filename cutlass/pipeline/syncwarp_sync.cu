/* demo-meta
{
  "id": "cutlass.pipeline.syncwarp_sync",
  "learned": false,
  "title": "cutlass::detail::SyncwarpSync · 使用 warp 同步策略",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::detail::SyncwarpSync": "GenericBarrier 可选的 warp 同步策略。"
  },
  "knowledge_points": [
    "每个线程写共享内存，策略同步后检查相邻 lane 的值。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/barrier.h>

__global__ void probe() {
    __shared__ int values[32];
    int lane = threadIdx.x;
    values[lane] = lane + 7;
    cutlass::detail::SyncwarpSync::sync();
    assert(values[lane ^ 1] == (lane ^ 1) + 7);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
