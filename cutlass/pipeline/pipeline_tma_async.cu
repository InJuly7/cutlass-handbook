/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_tma_async",
  "learned": false,
  "title": "PipelineTmaAsync - 定义多槽 TMA 流水线类型",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineTmaAsync": "用每槽一对屏障管理异步传输和槽位复用. Params 指定事务字节数, 生产者和消费者."
  },
  "knowledge_points": [
    "两槽流水线拥有两槽的游标类型和共享屏障存储类型. 后续依次配置角色, 参与者和事务大小."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_state",
    "cutlass.pipeline.cluster_barrier",
    "cute.arch.transaction_barrier"
  ]
}
*/
#include <cassert>
#include <cutlass/pipeline/pipeline.hpp>
#include <type_traits>

__global__ void probe() {
    using Pipe = cutlass::PipelineTmaAsync<2>;
    static_assert(std::is_same_v<Pipe::PipelineState, cutlass::PipelineState<2>>);
    static_assert(sizeof(Pipe::SharedStorage) >= 4 * sizeof(uint64_t));
    Pipe::Params params{};
    static_assert(sizeof(params) > 0);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
