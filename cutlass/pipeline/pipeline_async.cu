/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_async",
  "learned": false,
  "title": "PipelineAsync - 用两组屏障管理普通共享内存槽",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineAsync": "full 屏障通知消费者可读, empty 屏障通知生产者可重用槽位."
  },
  "knowledge_points": [
    "用 2 个槽交接 3 次. 验证第一次与第三次使用相同槽位, 且每轮读取对应的值."
  ],
  "prerequisites": [
    "cutlass.pipeline.producer_get_barrier",
    "cutlass.pipeline.consumer_release",
    "cutlass.pipeline.cluster_barrier",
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
            cutlass::arch::ClusterBarrier::arrive(pipe.producer_get_barrier(writer));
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
