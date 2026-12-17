/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_umma_async_stages",
  "learned": false,
  "title": "PipelineUmmaAsync::Stages · 从 UMMA 流水线取得槽数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineUmmaAsync::Stages": "从 UMMA 流水线取得槽数"
  },
  "knowledge_points": [
    "用公开的 3 个槽构造与流水线一致的游标。使用编译期断言比较游标类型。"
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_umma_async",
    "cutlass.pipeline.pipeline_state"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

using PipelineUmmaAsync = cutlass::PipelineUmmaAsync<3>;
using Cursor = cutlass::PipelineState<PipelineUmmaAsync::Stages>;

int main() {
    static_assert(PipelineUmmaAsync::Stages == 3);
    static_assert(std::is_same_v<Cursor, PipelineUmmaAsync::PipelineState>);
}
