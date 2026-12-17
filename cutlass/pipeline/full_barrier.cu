/* demo-meta
{
  "id": "cutlass.pipeline.full_barrier",
  "learned": false,
  "title": "FullBarrier · 识别流水线满槽屏障",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FullBarrier": "识别流水线满槽屏障"
  },
  "knowledge_points": [
    "普通异步流水线的满槽使用 ClusterBarrier. 支持事务的流水线用 ClusterTransactionBarrier 追踪完成字节数."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_transaction_async",
    "cute.arch.transaction_barrier",
    "cutlass.pipeline.cluster_barrier"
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
    static_assert(std::is_same_v<Async::FullBarrier, cutlass::arch::ClusterBarrier>);
    static_assert(std::is_same_v<Tx::FullBarrier, cutlass::arch::ClusterTransactionBarrier>);
}
