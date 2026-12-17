/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_tma_umma_async_stages",
  "learned": false,
  "title": "PipelineTmaUmmaAsync::Stages · 从 TMA 到 UMMA 的流水线取得槽数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineTmaUmmaAsync::Stages": "从 TMA 到 UMMA 的流水线取得槽数"
  },
  "knowledge_points": [
    "用公开的 4 个槽构造与流水线一致的游标。使用编译期断言比较游标类型。"
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_tma_umma_async",
    "cutlass.pipeline.pipeline_state"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

using PipelineTmaUmmaAsync = cutlass::PipelineTmaUmmaAsync<4>;
using Cursor = cutlass::PipelineState<PipelineTmaUmmaAsync::Stages>;

int main() {
    static_assert(PipelineTmaUmmaAsync::Stages == 4);
    static_assert(std::is_same_v<Cursor, PipelineTmaUmmaAsync::PipelineState>);
}
