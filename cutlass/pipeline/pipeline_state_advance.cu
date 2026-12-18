/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_state_advance",
  "learned": false,
  "title": "PipelineState::advance - 一次跨过多个槽",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineState::advance": "将游标推进给定的步数并更新三个状态字段."
  },
  "knowledge_points": [
    "三槽游标由 (1,0,1) 前进 5 步跨越两圈, 到达 (0,0,6)."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_state_index",
    "cutlass.pipeline.pipeline_state_phase",
    "cutlass.pipeline.pipeline_state_count"
  ]
}
*/
#include <cassert>
#include <cutlass/pipeline/pipeline.hpp>
#include <type_traits>

__global__ void probe() {
    using PipelineState = cutlass::PipelineState<3>;
    PipelineState state(1, 0, 1);
    using Advance = PipelineState& (PipelineState::*)(uint32_t);
    static_assert(std::is_same_v<decltype(static_cast<Advance>(&PipelineState::advance)), Advance>);
    state.advance(5);
    assert(state.index() == 0 && state.phase() == 0 && state.count() == 6);
    state.advance<3>();
    assert(state.index() == 0 && state.phase() == 1 && state.count() == 9);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
