/* demo-meta
{
  "id": "cutlass.pipeline.empty_barrier",
  "learned": false,
  "title": "EmptyBarrier - 识别流水线空槽屏障",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "EmptyBarrier": "识别流水线空槽屏障"
  },
  "knowledge_points": [
    "普通流水线与事务流水线的空槽都用 ClusterBarrier. 每个流水线槽位各持有一个."
  ],
  "prerequisites": [
    "cutlass.pipeline.full_barrier"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <utility>
#include <cutlass/pipeline/pipeline.hpp>

int main() {
    using Async = cutlass::PipelineAsync<2>;
    using Tx = cutlass::PipelineTransactionAsync<2>;
    static_assert(std::is_same_v<Async::EmptyBarrier, cutlass::arch::ClusterBarrier>);
    static_assert(std::is_same_v<Tx::EmptyBarrier, cutlass::arch::ClusterBarrier>);
    static_assert(sizeof(Tx::SharedStorage) == 2 * (sizeof(Tx::EmptyBarrier) + sizeof(Tx::FullBarrier)));
}
