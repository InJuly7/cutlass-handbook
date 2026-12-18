/* demo-meta
{
  "id": "cutlass.pipeline.syncwarp_sync_member",
  "learned": false,
  "title": "SyncwarpSync::sync - 同步同一 warp 的线程",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SyncwarpSync::sync": "策略类的静态同步成员, 执行 warp 范围的同步."
  },
  "knowledge_points": [
    "每个线程写共享内存, 策略同步后检查相邻 lane 的值."
  ],
  "prerequisites": [
    "cutlass.pipeline.syncwarp_sync"
  ]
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
