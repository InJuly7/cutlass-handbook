/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_tma_umma_async",
  "learned": false,
  "title": "PipelineTmaUmmaAsync · 配置 Blackwell 流水线",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "lesson": "primitive",
  "primitives": {
    "PipelineTmaUmmaAsync": "把 TMA 的事务完成同步给 UMMA 消费者，并按 MMA 使用的 CTA 组释放空槽。"
  },
  "knowledge_points": [
    "检查双 CTA 配置的形状与事务屏障，验证循环阶段状态。"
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
    using Pipe = cutlass::PipelineTmaUmmaAsync<2, Atom, Atom>;
    static_assert(std::is_same_v<typename Pipe::FullBarrier, cutlass::arch::ClusterTransactionBarrier>);
    static_assert(cute::size(typename Pipe::AtomThrShape_MNK{}) == 2);
    static_assert(Pipe::Stages == 2);
    static_assert(std::is_same_v<typename Pipe::PipelineState, cutlass::PipelineState<2>>);
}
