/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_tma_transform_async",
  "learned": false,
  "title": "PipelineTmaTransformAsync · 配置 Blackwell 流水线",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "lesson": "primitive",
  "primitives": {
    "PipelineTmaTransformAsync": "在 TMA 生产者和元素转换消费者之间管理共享内存槽，保留事务屏障及处理组形状。"
  },
  "knowledge_points": [
    "核对阶段数、事务屏障类型和两个 CTA 的处理组形状。"
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_state",
    "cute.layout.shape",
    "cutlass.pipeline.pipeline_tma_async",
    "cute.arch.transaction_barrier",
    "cute.layout.size",
    "cutlass.pipeline.full_barrier"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

int main() {
    using Atom = cute::Shape<cute::_2, cute::_1, cute::_1>;
    using Pipe = cutlass::PipelineTmaTransformAsync<2, Atom>;
    static_assert(std::is_same_v<typename Pipe::FullBarrier, cutlass::arch::ClusterTransactionBarrier>);
    static_assert(cute::size(typename Pipe::AtomThrShape_MNK{}) == 2);
    static_assert(Pipe::Stages == 2);
    static_assert(std::is_same_v<typename Pipe::PipelineState, cutlass::PipelineState<2>>);
}
