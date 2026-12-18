/* demo-meta
{
  "id": "cutlass.pipeline.tma_num_consumers",
  "learned": false,
  "title": "PipelineTmaAsync::Params::num_consumers - 指定消费端参加释放屏障的线程数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineTmaAsync::Params::num_consumers": "指定消费端参加释放屏障的线程数."
  },
  "knowledge_points": [
    "指定消费端参加释放屏障的线程数."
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
    static_assert(std::is_same_v<decltype(PipelineTmaAsync::Params::num_consumers), uint32_t>);
    assert(params.num_consumers == 0);
    params.num_consumers = 32;
    assert(params.num_consumers == (32));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
