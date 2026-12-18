/* demo-meta
{
  "id": "cutlass.pipeline.consumer_release",
  "learned": false,
  "title": "consumer_release - 通知生产者允许复用槽位",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "consumer_release": "消费者完成读取后, 向空槽屏障发送到达信号."
  },
  "knowledge_points": [
    "两个槽循环使用 5 次. 所有 32 个消费者都释放后, 生产者才能再次获得同一槽."
  ],
  "prerequisites": [
    "cutlass.pipeline.consumer_wait",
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
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
