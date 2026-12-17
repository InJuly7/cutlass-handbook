/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_clc_fetch_async",
  "learned": false,
  "title": "PipelineCLCFetchAsync · 配置 Blackwell 流水线",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "lesson": "primitive",
  "primitives": {
    "PipelineCLCFetchAsync": "用事务屏障跟踪 Cluster Launch Control 异步响应，空槽屏障等待读取者释放。"
  },
  "knowledge_points": [
    "核对两类共享屏障和循环阶段状态，响应处理可按槽复用。"
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_state",
    "cute.layout.shape",
    "cutlass.pipeline.cluster_barrier",
    "cute.arch.transaction_barrier",
    "cutlass.pipeline.empty_barrier"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

int main() {
    using Atom = cute::Shape<cute::_2, cute::_1, cute::_1>;
    using Pipe = cutlass::PipelineCLCFetchAsync<2, Atom>;
    static_assert(std::is_same_v<typename Pipe::FullBarrier, cutlass::arch::ClusterTransactionBarrier>);
    static_assert(std::is_same_v<typename Pipe::EmptyBarrier, cutlass::arch::ClusterBarrier>);
    static_assert(Pipe::Stages == 2);
    static_assert(std::is_same_v<typename Pipe::PipelineState, cutlass::PipelineState<2>>);
}
