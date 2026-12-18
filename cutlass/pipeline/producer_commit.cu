/* demo-meta
{
  "id": "cutlass.pipeline.producer_commit",
  "learned": false,
  "title": "producer_commit - 向消费者发布当前槽",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "producer_commit": "为当前写阶段的 full 屏障记一次生产者到达."
  },
  "knowledge_points": [
    "写槽, 提交, 等待并读取, 连续交接 3 次. 每轮核对读到的是当前值."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_async",
    "cutlass.pipeline.pipeline_state_index",
    "cutlass.pipeline.pipeline_state_phase",
    "cutlass.pipeline.tma_thread_category"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

__global__ void probe() {
    using Pipe = cutlass::PipelineAsync<2>;
    alignas(16) __shared__ unsigned char raw[sizeof(Pipe::SharedStorage)];
    __shared__ int slots[2];
    auto& storage = *reinterpret_cast<Pipe::SharedStorage*>(raw);
    Pipe::Params params;
    params.role = Pipe::ThreadCategory::ProducerConsumer;
    Pipe pipe(storage, params);
    __syncthreads();

    if (threadIdx.x == 0) {
        auto writer = cutlass::make_producer_start_state<Pipe>();
        Pipe::PipelineState reader;
        for (int i = 0; i < 3; ++i) {
            pipe.producer_acquire(writer);
            assert(reader.index() == i % 2 && reader.phase() == i / 2);
            slots[writer.index()] = i + 7;
            pipe.producer_commit(writer);
            pipe.consumer_wait(reader);
            assert(slots[reader.index()] == i + 7);
            pipe.consumer_release(reader);
            ++writer;
            ++reader;
        }
    }
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
