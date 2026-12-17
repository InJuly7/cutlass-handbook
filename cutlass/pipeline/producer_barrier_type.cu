/* demo-meta
{
  "id": "cutlass.pipeline.producer_barrier_type",
  "learned": false,
  "title": "ProducerBarrierType · 查询生产者屏障的底层字类型",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ProducerBarrierType": "查询生产者屏障的底层字类型"
  },
  "knowledge_points": [
    "在 TMA 流水线中, 获取生产者屏障指针的接口返回 ProducerBarrierType*, 指向 64 位事务屏障存储."
  ],
  "prerequisites": [
    "cutlass.pipeline.producer_get_barrier"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <utility>
#include <cutlass/pipeline/pipeline.hpp>

int main() {
    using Pipe = cutlass::PipelineTmaAsync<2>;
    using Pointer = decltype(std::declval<Pipe&>().producer_get_barrier(Pipe::PipelineState{}));
    static_assert(std::is_same_v<Pointer, Pipe::ProducerBarrierType*>);
    static_assert(std::is_same_v<Pipe::ProducerBarrierType, uint64_t>);
}
