/* demo-meta
{
  "id": "cutlass.pipeline.tma_transaction_bytes",
  "learned": false,
  "title": "PipelineTmaAsync::Params::transaction_bytes - 每次 TMA 事务等待的字节数, 与槽数无关",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineTmaAsync::Params::transaction_bytes": "每次 TMA 事务等待的字节数, 与槽数无关."
  },
  "knowledge_points": [
    "每次 TMA 事务等待的字节数, 与槽数无关."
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
    static_assert(std::is_same_v<decltype(PipelineTmaAsync::Params::transaction_bytes), uint32_t>);
    assert(params.transaction_bytes == 0);
    params.transaction_bytes = 1024;
    assert(params.transaction_bytes == (1024));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
