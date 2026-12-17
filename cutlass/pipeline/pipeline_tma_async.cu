/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_tma_async",
  "learned": false,
  "title": "PipelineTmaAsync · 配置流水线的参与者与事务大小",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineTmaAsync": "用每槽一对屏障管理异步传输和槽位复用. Params 指定事务字节数、生产者和消费者."
  },
  "knowledge_points": [
    "两槽流水线的两类屏障各有两个. transaction_bytes 是一次加载的字节数, 无需乘以槽数."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_state",
    "cutlass.pipeline.cluster_barrier",
    "cute.arch.transaction_barrier"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

using namespace cute;

int main() {
    using Pipe = cutlass::PipelineTmaAsync<2>;
    Pipe::Params params{};
    params.transaction_bytes = 1024;
    params.num_consumers = 32;
    params.role = Pipe::ThreadCategory::ProducerConsumer;
    static_assert(Pipe::Stages == 2);
    static_assert(std::extent_v<decltype(Pipe::SharedStorage::full_barrier_)> == 2);
    static_assert(std::extent_v<decltype(Pipe::SharedStorage::empty_barrier_)> == 2);
    assert(params.num_producers == 1 && params.transaction_bytes == 1024);
}
