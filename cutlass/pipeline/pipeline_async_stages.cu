/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_async_stages",
  "learned": false,
  "title": "PipelineAsync::Stages · 从异步流水线取得槽数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineAsync::Stages": "从异步流水线取得槽数"
  },
  "knowledge_points": [
    "一个 warp 用公开的 2 个槽构造与流水线一致的游标。检查游标前进 3 次后的槽号和相位。"
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_async",
    "cutlass.pipeline.pipeline_state"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

using PipelineAsync = cutlass::PipelineAsync<2>;
using Cursor = cutlass::PipelineState<PipelineAsync::Stages>;

__global__ void check() {
    static_assert(PipelineAsync::Stages == 2);
    static_assert(std::is_same_v<Cursor, PipelineAsync::PipelineState>);
    Cursor cursor;
    cursor.advance(2 + 1);
    assert(cursor.index() == 1 && cursor.phase() == 1);
}

int main() {
    check<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
