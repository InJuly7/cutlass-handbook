/* demo-meta
{
  "id": "cutlass.pipeline.consumer_wait",
  "learned": false,
  "title": "consumer_wait · 等待当前槽完成事务",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "consumer_wait": "等待满槽屏障达到当前读相位, 不主动释放槽位."
  },
  "knowledge_points": [
    "零字节事务由 leader 的到达完成, 所有消费者返回时读游标仍是初值."
  ],
  "prerequisites": [
    "cutlass.pipeline.producer_acquire",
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
    Pipe::PipelineState reader;
    pipeline.consumer_wait(reader);
    assert(reader.index() == 0 && reader.phase() == 0);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
