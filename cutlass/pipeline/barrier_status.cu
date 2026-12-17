/* demo-meta
{
  "id": "cutlass.pipeline.barrier_status",
  "learned": false,
  "title": "BarrierStatus · 表示屏障探测的结果",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "BarrierStatus": "用枚举区分当前阶段已完成和仍须等待。"
  },
  "knowledge_points": [
    "把布尔探测结果转换成枚举并验证已完成和未完成两种情况。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/pipeline/pipeline.hpp>

int main() {
    using cutlass::BarrierStatus;
    const auto ready = static_cast<BarrierStatus>(true);
    const auto pending = static_cast<BarrierStatus>(false);
    assert(ready == BarrierStatus::WaitDone);
    assert(pending == BarrierStatus::WaitAgain);
}
