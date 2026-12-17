/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_tma_async_stages",
  "learned": false,
  "title": "PipelineTmaAsync::Stages · 从 Hopper TMA 流水线取得槽数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineTmaAsync::Stages": "从 Hopper TMA 流水线取得槽数"
  },
  "knowledge_points": [
    "一个 warp 根据公开的 3 个槽构造游标。前进 4 次后，核对槽号为 1 且相位翻转。"
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_tma_async",
    "cutlass.pipeline.pipeline_state"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

using PipelineTmaAsync = cutlass::PipelineTmaAsync<3>;
using Cursor = cutlass::PipelineState<PipelineTmaAsync::Stages>;

__global__ void check() {
    static_assert(PipelineTmaAsync::Stages == 3);
    static_assert(std::is_same_v<Cursor, PipelineTmaAsync::PipelineState>);
    Cursor cursor;
    cursor.advance(3 + 1);
    assert(cursor.index() == 1 && cursor.phase() == 1);
}

int main() {
    check<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
