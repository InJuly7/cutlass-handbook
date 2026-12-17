/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_umma_consumer_async",
  "learned": false,
  "title": "PipelineUmmaConsumerAsync · 配置 Blackwell 流水线",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "lesson": "primitive",
  "primitives": {
    "PipelineUmmaConsumerAsync": "在普通异步生产者与 UMMA 消费者之间交接共享槽。消费者通过 UMMA 完成通知释放槽位。"
  },
  "knowledge_points": [
    "检查该流水线沿用 PipelineAsync 存储，且记录 UMMA 双 CTA 的形状。"
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_state",
    "cute.layout.shape",
    "cutlass.pipeline.pipeline_async",
    "cute.layout.size"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

int main() {
    using Atom = cute::Shape<cute::_2, cute::_1, cute::_1>;
    using Pipe = cutlass::PipelineUmmaConsumerAsync<2, Atom>;
    static_assert(std::is_same_v<typename Pipe::SharedStorage, typename cutlass::PipelineAsync<2>::SharedStorage>);
    static_assert(cute::size(typename Pipe::AtomThrShape_MNK{}) == 2);
    static_assert(Pipe::Stages == 2);
    static_assert(std::is_same_v<typename Pipe::PipelineState, cutlass::PipelineState<2>>);
}
