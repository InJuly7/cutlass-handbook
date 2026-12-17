/* demo-meta
{
  "id": "cutlass.pipeline.producer_expect_transaction",
  "learned": false,
  "title": "producer_expect_transaction · 验证生产者到达与事务字节计数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "producer_expect_transaction": "在 PipelineTransactionAsync 上先登记本阶段的预期字节，再通过 producer_commit 提交生产者到达。"
  },
  "knowledge_points": [
    "先提交到达，再显式完成字节计数，消费者在两个条件都满足后才能取走数据。"
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_transaction_async"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

__global__ void probe() {
    using Pipe = cutlass::PipelineTransactionAsync<2>;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    alignas(16) __shared__ unsigned char raw[sizeof(Pipe::SharedStorage)];
    __shared__ int slots[2];
    auto& storage = *reinterpret_cast<Pipe::SharedStorage*>(raw);

    Pipe::Params params;
    params.role = Pipe::ThreadCategory::ProducerConsumer;
    params.transaction_bytes = sizeof(int);
    Pipe pipe(storage, params);
    __syncwarp();

    if (threadIdx.x == 0) {
        auto writer = cutlass::make_producer_start_state<Pipe>();
        Pipe::PipelineState reader;
        for (int i = 0; i < 3; ++i) {
            pipe.producer_acquire(writer);
            auto* barrier = pipe.producer_get_barrier(writer);
            slots[writer.index()] = i + 41;
            pipe.producer_expect_transaction(writer);
            pipe.producer_commit(writer);
            assert(pipe.consumer_try_wait(reader) == cutlass::BarrierStatus::WaitAgain);
            Barrier::complete_transaction(barrier, 0, sizeof(int));
            pipe.consumer_wait(reader);
            assert(slots[reader.index()] == i + 41);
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
