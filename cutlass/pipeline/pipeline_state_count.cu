/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_state_count",
  "learned": false,
  "title": "PipelineState::count - 计数不会随槽号回绕",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineState::count": "计数不会随槽号回绕, 每递增一次累计计数加一."
  },
  "knowledge_points": [
    "计数不会随槽号回绕, 每递增一次累计计数加一."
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
    static_assert(std::is_same_v<decltype(&PipelineState::count), uint32_t (PipelineState::*)() const>);
    for (int i = 0; i < 6; ++i) {
        assert(state.count() == i);
        ++state;
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
