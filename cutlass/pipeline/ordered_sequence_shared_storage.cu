/* demo-meta
{
  "id": "cutlass.pipeline.ordered_sequence_shared_storage",
  "learned": false,
  "title": "OrderedSequenceBarrierSharedStorage · 读取有序流水线的屏障存储形状",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OrderedSequenceBarrierSharedStorage": "读取有序流水线的屏障存储形状"
  },
  "knowledge_points": [
    "用 2 个循环槽和 3 个接力组构造存储. 检查两个数组维度以及对应的 OrderedSequenceBarrier 存储类型."
  ],
  "prerequisites": [
    "cutlass.pipeline.ordered_sequence_length"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <utility>
#include <cutlass/pipeline/pipeline.hpp>

int main() {
    using Order = cutlass::OrderedSequenceBarrier<2, 3>;
    using Storage = cutlass::PipelineDetail::OrderedSequenceBarrierSharedStorage<
        Order::SequenceDepth, Order::SequenceLength>;
    using Entries = decltype(std::declval<Storage>().barrier_);
    static_assert(std::is_same_v<Storage, Order::SharedStorage>);
    static_assert(std::extent_v<Entries, 0> == 2 && std::extent_v<Entries, 1> == 3);
}
