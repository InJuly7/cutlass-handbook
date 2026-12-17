/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_umma_async",
  "learned": false,
  "title": "PipelineUmmaAsync · 给 UMMA 生产者绑定完成通知",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineUmmaAsync": "给 UMMA 生产者绑定完成通知"
  },
  "knowledge_points": [
    "比较单 CTA 和双 CTA 配置的 Atom 形状. 两者都复用同槽数的异步流水线存储."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_async",
    "cute.layout.shape",
    "cute.layout.size"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

int main() {
    using One = cutlass::PipelineUmmaAsync<3>;
    using Two = cutlass::PipelineUmmaAsync<3, cute::Shape<cute::_2, cute::_1, cute::_1>>;
    static_assert(cute::size(One::AtomThrShape_MNK{}) == 1);
    static_assert(cute::size(Two::AtomThrShape_MNK{}) == 2);
    static_assert(std::is_same_v<One::SharedStorage, cutlass::PipelineAsync<3>::SharedStorage>);
    static_assert(std::is_same_v<Two::SharedStorage, One::SharedStorage>);
}
