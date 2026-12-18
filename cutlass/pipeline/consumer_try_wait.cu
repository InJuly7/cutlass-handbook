/* demo-meta
{
  "id": "cutlass.pipeline.consumer_try_wait",
  "learned": false,
  "title": "consumer_try_wait - 取得槽位等待令牌",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "consumer_try_wait": "尝试等待当前读槽, 把令牌传给 consumer_wait 以保证最终可读."
  },
  "knowledge_points": [
    "提交前得到 WaitAgain, 提交后用同一令牌完成等待, 再检查得到 WaitDone. 验证 2 个槽经过 3 次交接."
  ],
  "prerequisites": [
    "cutlass.pipeline.producer_commit",
    "cutlass.pipeline.consumer_token",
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
            cutlass::ConsumerToken token = pipe.consumer_try_wait(reader);
            assert(token == cutlass::BarrierStatus::WaitAgain);
            pipe.producer_commit(writer);
            pipe.consumer_wait(reader, token);
            assert(pipe.consumer_try_wait(reader) == cutlass::BarrierStatus::WaitDone);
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
