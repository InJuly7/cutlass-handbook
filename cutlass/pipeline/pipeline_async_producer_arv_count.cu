/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_async_producer_arv_count",
  "learned": false,
  "title": "PipelineAsync::Params::producer_arv_count - 配置 full 屏障的生产到达次数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineAsync::Params::producer_arv_count": "配置 full 屏障的生产到达次数"
  },
  "knowledge_points": [
    "32 个生产线程分别写入一格. 收到全部 32 次到达后, 一个消费者读取全部数据并释放槽位; 两轮均复用同一槽."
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
    static_assert(std::is_same_v<decltype(PipelineAsync::Params::producer_arv_count), uint32_t>);
    alignas(16) __shared__ unsigned char raw[sizeof(PipelineAsync::SharedStorage)];
    __shared__ int values[32];
    auto& storage = *reinterpret_cast<PipelineAsync::SharedStorage*>(raw);
    PipelineAsync::Params params;
    params.role = PipelineAsync::ThreadCategory::ProducerConsumer;
    params.producer_arv_count = 32;
    PipelineAsync pipe(storage, params);
    __syncwarp();
    auto writer = cutlass::make_producer_start_state<PipelineAsync>();
    PipelineAsync::PipelineState reader;
    for (int step = 0; step < 2; ++step) {
        pipe.producer_acquire(writer);
        values[threadIdx.x] = step * 32 + threadIdx.x;
        pipe.producer_commit(writer);
        if (threadIdx.x == 0) {
            pipe.consumer_wait(reader);
            for (int i = 0; i < 32; ++i) assert(values[i] == step * 32 + i);
            pipe.consumer_release(reader);
        }
        __syncwarp();
        ++writer;
        ++reader;
    }
}
int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
