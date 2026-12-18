/* demo-meta
{
  "id": "cutlass.pipeline.producer_tail",
  "learned": false,
  "title": "producer_tail · 退出前等所有槽释放",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "producer_tail": "从下一写入位置开始, 等待每个槽的空槽屏障. 参数按值传递."
  },
  "knowledge_points": [
    "最后一次释放并递增游标后等待, 返回时调用方的游标仍指向槽 1."
  ],
  "prerequisites": [
    "cutlass.pipeline.consumer_release",
    "cutlass.pipeline.pipeline_state_index",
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
    Pipe::PipelineState reader;
    for (int i = 0; i < 5; ++i) {
        pipeline.producer_acquire(writer);
        pipeline.consumer_wait(reader);
        assert(reader.index() == i % 2);
        pipeline.consumer_release(reader);
        ++writer;
        ++reader;
    }
    pipeline.producer_tail(writer);
    assert(writer.index() == 1);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
