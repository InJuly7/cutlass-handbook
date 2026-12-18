/* demo-meta
{
  "id": "cutlass.pipeline.named_barrier_sync",
  "learned": false,
  "title": "NamedBarrier::sync - 在指定编号屏障同步",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "NamedBarrier::sync": "让指定数量的线程在同一编号的命名屏障汇合."
  },
  "knowledge_points": [
    "32 个线程各写一格, 同步后读取相邻线程写入的值.",
    "重载可接收 ReservedNamedBarriers 枚举值, 使用库保留的屏障编号; 第二次同步后读取另一个 lane 发布的值."
  ],
  "prerequisites": [
    "cutlass.pipeline.named_barrier",
    "cutlass.pipeline.reserved_named_barriers"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;

__global__ void probe() {
    __shared__ int buf[32];
    int i = threadIdx.x;
    buf[i] = 2 * i;
    cutlass::arch::NamedBarrier::sync(32, 0);
    assert(buf[i ^ 1] == 2 * (i ^ 1));
    __syncwarp();
    buf[i] = 3 * i;
    cutlass::arch::NamedBarrier::sync(32, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
    assert(buf[i ^ 1] == 3 * (i ^ 1));
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
