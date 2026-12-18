/* demo-meta
{
  "id": "cutlass.pipeline.producer_get_barrier",
  "learned": false,
  "title": "producer_get_barrier - 取当前槽的传输屏障",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "producer_get_barrier": "返回与生产游标对应的满槽屏障地址, 可传给 TMA 加载."
  },
  "knowledge_points": [
    "切换到另一槽后地址不同, 绕回第一槽时地址相同而相位发生变化."
  ],
  "prerequisites": [
    "cutlass.pipeline.producer_start",
    "cute.layout.make_shape",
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
    auto* first = pipeline.producer_get_barrier(writer);
    ++writer;
    assert(pipeline.producer_get_barrier(writer) != first);
    ++writer;
    assert(pipeline.producer_get_barrier(writer) == first && writer.phase() == 0);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
