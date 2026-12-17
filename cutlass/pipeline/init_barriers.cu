/* demo-meta
{
  "id": "cutlass.pipeline.init_barriers",
  "learned": false,
  "title": "init_barriers · 显式初始化流水线的屏障",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "init_barriers": "显式初始化流水线的屏障"
  },
  "knowledge_points": [
    "先构造对象并关闭自动初始化, 再建立屏障. 完成一次共享槽的生产、消费与归还."
  ],
  "prerequisites": [
    "cutlass.pipeline.producer_commit",
    "cutlass.pipeline.consumer_release"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

__global__ void verify() {
    using Pipe = cutlass::PipelineAsync<2>;
    alignas(16) __shared__ unsigned char bytes[sizeof(Pipe::SharedStorage)];
    __shared__ int slot;
    auto& storage = *reinterpret_cast<Pipe::SharedStorage*>(bytes);
    Pipe::Params config{};
    config.role = Pipe::ThreadCategory::ProducerConsumer;
    Pipe pipe(storage, config, cute::false_type{});
    Pipe::init_barriers(storage, config);
    __syncthreads();
    if (threadIdx.x == 0) {
        auto writer = cutlass::make_producer_start_state<Pipe>();
        Pipe::PipelineState reader;
        pipe.producer_acquire(writer);
        slot = 42;
        pipe.producer_commit(writer);
        pipe.consumer_wait(reader);
        assert(slot == 42);
        pipe.consumer_release(reader);
    }
}

int main() {

    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
