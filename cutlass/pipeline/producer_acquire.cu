/* demo-meta
{
  "id": "cutlass.pipeline.producer_acquire",
  "learned": false,
  "title": "producer_acquire · 等待可写槽位",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "producer_acquire": "等待空槽屏障并由 leader 登记本轮预期字节数. 此调用不会自动推进游标."
  },
  "knowledge_points": [
    "把事务字节数设为 0 以隔离屏障行为. 第一次取得空槽后槽号仍为 0."
  ],
  "prerequisites": [
    "cutlass.pipeline.producer_start",
    "cute.layout.make_shape",
    "cutlass.pipeline.pipeline_state_index",
    "cutlass.pipeline.pipeline_state_phase",
    "cutlass.pipeline.tma_thread_category",
    "cutlass.pipeline.tma_transaction_bytes",
    "cutlass.pipeline.tma_num_consumers",
    "cutlass.pipeline.tma_is_leader"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

using namespace cute;

__global__ void probe() {
    using Pipe = cutlass::PipelineTmaAsync<2>;
    alignas(16) __shared__ unsigned char raw[sizeof(Pipe::SharedStorage)];
    auto& storage = *reinterpret_cast<Pipe::SharedStorage*>(raw);
    Pipe::Params params{};
    params.role = Pipe::ThreadCategory::ProducerConsumer;
    params.is_leader = threadIdx.x == 0;
    params.num_consumers = 32;
    params.transaction_bytes = 0;
    Pipe pipeline(storage, params, make_shape(_1{}, _1{}, _1{}));
    __syncthreads();
    auto writer = cutlass::make_producer_start_state<Pipe>();
    pipeline.producer_acquire(writer);
    assert(writer.index() == 0 && writer.phase() == 1);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
