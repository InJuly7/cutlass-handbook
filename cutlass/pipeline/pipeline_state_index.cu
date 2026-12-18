/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_state_index",
  "learned": false,
  "title": "PipelineState::index - 两个槽交替",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineState::index": "两个槽交替, 槽号序列为 0, 1, 0, 1."
  },
  "knowledge_points": [
    "两个槽交替, 槽号序列为 0, 1, 0, 1."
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
    static_assert(std::is_same_v<decltype(&PipelineState::index), int (PipelineState::*)() const>);
    for (int i = 0; i < 6; ++i) {
        assert(state.index() == i % 2);
        ++state;
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
