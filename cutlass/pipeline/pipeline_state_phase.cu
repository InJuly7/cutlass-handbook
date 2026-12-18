/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_state_phase",
  "learned": false,
  "title": "PipelineState::phase - 每绕过所有槽位翻转相位",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineState::phase": "每绕过所有槽位翻转相位, 双槽每两步翻转一次."
  },
  "knowledge_points": [
    "每绕过所有槽位翻转相位, 双槽每两步翻转一次."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_state"
  ]
}
*/
#include <cassert>
#include <cutlass/pipeline/pipeline.hpp>
#include <type_traits>

__global__ void probe() {
    using PipelineState = cutlass::PipelineState<2>;
    PipelineState state;
    static_assert(std::is_same_v<decltype(&PipelineState::phase), uint32_t (PipelineState::*)() const>);
    for (int i = 0; i < 6; ++i) {
        assert(state.phase() == (i / 2) % 2);
        ++state;
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
