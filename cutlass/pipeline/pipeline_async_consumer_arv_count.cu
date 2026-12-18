/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_async_consumer_arv_count",
  "learned": false,
  "title": "PipelineAsync::Params::consumer_arv_count - 配置 empty 屏障的消费到达次数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineAsync::Params::consumer_arv_count": "配置 empty 屏障的消费到达次数"
  },
  "knowledge_points": [
    "一个生产线程写入 32 个值, 32 个消费者各自读取并到达. 释放满 32 次后, 下一轮才可复用同一槽."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_async",
    "cutlass.pipeline.producer_commit",
    "cutlass.pipeline.consumer_release",
    "cutlass.pipeline.producer_acquire",
    "cutlass.pipeline.consumer_wait",
    "cutlass.pipeline.tma_thread_category"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>
__global__ void probe() {
    using PipelineAsync = cutlass::PipelineAsync<1>;
    static_assert(std::is_same_v<decltype(PipelineAsync::Params::consumer_arv_count), uint32_t>);
    alignas(16) __shared__ unsigned char raw[sizeof(PipelineAsync::SharedStorage)];
    __shared__ int values[32];
    auto& storage = *reinterpret_cast<PipelineAsync::SharedStorage*>(raw);
    PipelineAsync::Params params;
    params.role = PipelineAsync::ThreadCategory::ProducerConsumer;
    params.consumer_arv_count = 32;
    PipelineAsync pipe(storage, params);
    __syncwarp();
    auto writer = cutlass::make_producer_start_state<PipelineAsync>();
    PipelineAsync::PipelineState reader;
    for (int step = 0; step < 2; ++step) {
        if (threadIdx.x == 0) {
            pipe.producer_acquire(writer);
            for (int i = 0; i < 32; ++i) values[i] = step * 32 + i;
            pipe.producer_commit(writer);
        }
        pipe.consumer_wait(reader);
        assert(values[threadIdx.x] == step * 32 + threadIdx.x);
        pipe.consumer_release(reader);
        __syncwarp();
        ++writer;
        ++reader;
    }
}
int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
