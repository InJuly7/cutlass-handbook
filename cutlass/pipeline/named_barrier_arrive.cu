/* demo-meta
{
  "id": "cutlass.pipeline.named_barrier_arrive",
  "learned": false,
  "title": "NamedBarrier::arrive · 让生产 warp 到达后继续",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "warp_reason": "生产 warp 和等待的消费 warp 各自参与同一个命名屏障.",
  "lesson": "primitive",
  "primitives": {
    "NamedBarrier::arrive": "发送到达信号. 同一编号的等待方仍需满足参与线程数."
  },
  "knowledge_points": [
    "生产 warp 写入共享内存, 到达后继续. 消费 warp 等待相同编号后检查数据."
  ],
  "prerequisites": [
    "cutlass.pipeline.named_barrier"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

__global__ void probe() {
    using B = cutlass::arch::NamedBarrier;
    __shared__ int shared[32];
    int i = threadIdx.x;
    if (i < 32) {
        shared[i] = i + 7;
        cutlass::arch::NamedBarrier::arrive(64, 0);
    } else {
        B::sync(64, 0);
        assert(shared[i - 32] == i - 25);
    }
}

int main() {
    probe<<<1, 64>>>();
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
