/* demo-meta
{
  "id": "cutlass.pipeline.consumer_barrier_type",
  "learned": false,
  "title": "ConsumerBarrierType · 查询消费者用于归还空槽的屏障字类型",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ConsumerBarrierType": "查询消费者用于归还空槽的屏障字类型"
  },
  "knowledge_points": [
    "从事务流水线读取消费者屏障的字类型并与空槽屏障声明的存储类型比较."
  ],
  "prerequisites": [
    "cutlass.pipeline.empty_barrier"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <utility>
#include <cutlass/pipeline/pipeline.hpp>

int main() {
    using Pipe = cutlass::PipelineTransactionAsync<2>;
    static_assert(std::is_same_v<Pipe::ConsumerBarrierType, Pipe::EmptyBarrier::ValueType>);
    static_assert(std::is_same_v<Pipe::ConsumerBarrierType, uint64_t>);
}
