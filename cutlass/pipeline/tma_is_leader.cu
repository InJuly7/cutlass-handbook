/* demo-meta
{
  "id": "cutlass.pipeline.tma_is_leader",
  "learned": false,
  "title": "PipelineTmaAsync::Params::is_leader - 一个 warp 中只有 lane 0 被标记为登记事务的 leader",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineTmaAsync::Params::is_leader": "一个 warp 中只有 lane 0 被标记为登记事务的 leader."
  },
  "knowledge_points": [
    "一个 warp 中只有 lane 0 被标记为登记事务的 leader."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_tma_async"
  ]
}
*/
#include <cassert>
#include <cutlass/pipeline/pipeline.hpp>
#include <type_traits>

__global__ void probe() {
    using PipelineTmaAsync = cutlass::PipelineTmaAsync<2>;
    PipelineTmaAsync::Params params{};
    static_assert(std::is_same_v<decltype(PipelineTmaAsync::Params::is_leader), uint32_t>);
    assert(params.is_leader == 0);
    params.is_leader = threadIdx.x == 0;
    assert(params.is_leader == (threadIdx.x == 0));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
