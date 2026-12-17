/* demo-meta
{
  "id": "cutlass.pipeline.producer_token",
  "learned": false,
  "title": "ProducerToken · 用令牌传递生产者试等结果",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ProducerToken": "用令牌传递生产者试等结果"
  },
  "knowledge_points": [
    "构造 WaitAgain 和 WaitDone 两种令牌. 核对其状态和同类令牌的比较结果."
  ],
  "prerequisites": [
    "cutlass.pipeline.barrier_status"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/pipeline/pipeline.hpp>

int main() {
    using TokenStatus = cutlass::BarrierStatus;
    cutlass::ProducerToken pending{TokenStatus::WaitAgain};
    cutlass::ProducerToken ready{TokenStatus::WaitDone};
    assert(pending == TokenStatus::WaitAgain && ready == TokenStatus::WaitDone);
    assert(!(pending == ready));
}
