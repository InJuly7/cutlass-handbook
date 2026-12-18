/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_transaction_async",
  "learned": false,
  "title": "PipelineTransactionAsync - 验证生产者到达与事务字节计数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "PipelineTransactionAsync": "通过事务屏障管理生产者写入, 等待事务字节清零后允许消费者访问共享内存."
  },
  "knowledge_points": [
    "用两个槽交接三次, 模拟共享写入的事务完成, 验证尚欠字节时消费者仍需等待."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_async",
    "cutlass.pipeline.tma_thread_category",
    "cutlass.pipeline.consumer_try_wait",
    "cutlass.pipeline.producer_commit",
    "cute.arch.complete_transaction",
    "cute.arch.arrive_and_expect_tx",
    "cutlass.pipeline.pipeline_state_index",
    "cutlass.pipeline.tma_transaction_bytes"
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
            Barrier::arrive_and_expect_tx(barrier, sizeof(int));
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
