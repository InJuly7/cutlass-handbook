/* demo-meta
{
  "id": "cutlass.pipeline.producer_start",
  "learned": false,
  "title": "make_producer_start_state · 从空槽开始写",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_producer_start_state": "初始化生产游标, 使它在第一次使用槽位时与默认消费游标处于相反相位."
  },
  "knowledge_points": [
    "两个游标起点都是槽 0. 写游标初始相位为 1, 读游标为 0."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_tma_async",
    "cutlass.pipeline.pipeline_state_index",
    "cutlass.pipeline.pipeline_state_phase"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

using namespace cute;

__global__ void probe() {
    using Pipe = cutlass::PipelineTmaAsync<2>;
    auto writer = cutlass::make_producer_start_state<Pipe>();
    Pipe::PipelineState reader;
    assert(writer.index() == 0 && reader.index() == 0);
    assert(writer.phase() == 1 && reader.phase() == 0);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
