/* demo-meta
{
  "id": "cutlass.pipeline.named_barrier_arrive_and_wait",
  "learned": false,
  "title": "NamedBarrier::arrive_and_wait - 在同一命名屏障到达并等待其他 warp",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "NamedBarrier::arrive_and_wait": "在同一命名屏障到达并等待其他 warp"
  },
  "knowledge_points": [
    "两个 warp 分别写入共享内存的不同区域. 经过同一个屏障后, 读取对方的写入值."
  ],
  "prerequisites": [
    "cutlass.pipeline.named_barrier",
    "cutlass.pipeline.named_barrier_arrive"
  ],
  "cuda_arch": "sm_90a",
  "warp_reason": "两个 warp 必须在同一个命名屏障交换共享内存数据."
}
*/
#include <cassert>
#include <cutlass/arch/barrier.h>

__global__ void probe() {
    __shared__ int shared[64];
    int i = threadIdx.x;
    shared[i] = i + 7;
    cutlass::arch::NamedBarrier::arrive_and_wait(64, 0);
    assert(shared[i ^ 32] == (i ^ 32) + 7);
}

int main() {
    probe<<<1, 64>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
