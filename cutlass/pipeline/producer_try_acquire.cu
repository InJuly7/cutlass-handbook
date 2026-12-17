/* demo-meta
{
  "id": "cutlass.pipeline.producer_try_acquire",
  "learned": false,
  "title": "producer_try_acquire · 试等流水线空槽",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "producer_try_acquire": "试等流水线空槽"
  },
  "knowledge_points": [
    "确认初始槽可取. 写过一整圈后, 未消费的槽返回 WaitAgain, 释放后同一位置可重新取得."
  ],
  "prerequisites": [
    "cutlass.pipeline.producer_commit",
    "cutlass.pipeline.producer_token",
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
    auto& storage = *reinterpret_cast<Pipe::SharedStorage*>(bytes);
    Pipe::Params config{};
    config.role = Pipe::ThreadCategory::ProducerConsumer;
    Pipe pipe(storage, config);
    __syncthreads();

    if (threadIdx.x == 0) {
        auto writer = cutlass::make_producer_start_state<Pipe>();
        Pipe::PipelineState reader;
        for (int i = 0; i < 2; ++i) {
            auto token = pipe.producer_try_acquire(writer);
            assert(token == cutlass::BarrierStatus::WaitDone);
            pipe.producer_acquire(writer, token);
            pipe.producer_commit(writer);
            ++writer;
        }
        assert(pipe.producer_try_acquire(writer) == cutlass::BarrierStatus::WaitAgain);
        pipe.consumer_wait(reader);
        pipe.consumer_release(reader);
        auto token = pipe.producer_try_acquire(writer);
        assert(token == cutlass::BarrierStatus::WaitDone);
        pipe.producer_acquire(writer, token);
    }
}

int main() {

    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
