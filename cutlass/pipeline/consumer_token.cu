/* demo-meta
{
  "id": "cutlass.pipeline.consumer_token",
  "learned": false,
  "title": "ConsumerToken - 把探测状态交给消费者",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "ConsumerToken": "保存消费者探测某一阶段时取得的屏障状态, 可传给后续等待操作."
  },
  "knowledge_points": [
    "从两种 BarrierStatus 构造令牌, 分别验证其比较结果."
  ],
  "prerequisites": [
    "cutlass.pipeline.barrier_status"
  ]
}
*/
#include <cassert>
#include <cutlass/pipeline/pipeline.hpp>

__global__ void probe() {
    const cutlass::ConsumerToken ready(cutlass::BarrierStatus::WaitDone);
    const cutlass::ConsumerToken pending(cutlass::BarrierStatus::WaitAgain);
    assert(ready == cutlass::BarrierStatus::WaitDone);
    assert(pending == cutlass::BarrierStatus::WaitAgain);
    assert(ready != cutlass::BarrierStatus::WaitAgain);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
