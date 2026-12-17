/* demo-meta
{
  "id": "cutlass.gemm.collective_mma_load_tail",
  "learned": false,
  "title": "CollectiveMma::load_tail · 主循环结束前等待读槽释放",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "cuda_arch": "sm_90a",
  "primitives": {
    "CollectiveMma::load_tail": "主循环生产者结束前，选出的 lane 等待所有已使用的输入槽由消费者归还。"
  },
  "knowledge_points": [
    "一个 warp 循环使用两个槽三次。归还后调用主循环收尾，核对写状态计数并确认设备成功退出。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_mma_tiled_mma",
    "cutlass.gemm.stage_count_fixed",
    "cutlass.gemm.kernel_tma_warp_specialized",
    "cutlass.pipeline.tma_pipeline"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = Shape<_64, _64, _64>;
using Cluster = Shape<_1, _1, _1>;
using CollectiveMma = cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    Half, Row, 8, Half, Col, 8, float, Block, Cluster,
    cutlass::gemm::collective::StageCount<2>,
    cutlass::gemm::KernelTmaWarpSpecialized>::CollectiveOp;

__global__ void verify() {
    static_assert(std::is_member_function_pointer_v<decltype(&CollectiveMma::load_tail)>);
    using Pipe = CollectiveMma::MainloopPipeline;
    alignas(16) __shared__ unsigned char raw[sizeof(Pipe::SharedStorage)];
    auto& storage = *reinterpret_cast<Pipe::SharedStorage*>(raw);
    Pipe::Params params{};
    params.role = Pipe::ThreadCategory::ProducerConsumer;
    params.is_leader = threadIdx.x == 0;
    params.num_consumers = 32;
    params.transaction_bytes = 0;
    Pipe pipeline(storage, params, Cluster{});
    __syncwarp();
    auto writer = cutlass::make_producer_start_state<Pipe>();
    Pipe::PipelineState reader;
    for (int tile = 0; tile < 3; ++tile) {
        pipeline.producer_acquire(writer);
        pipeline.consumer_wait(reader);
        pipeline.consumer_release(reader);
        ++writer;
        ++reader;
    }
    CollectiveMma collective;
    collective.load_tail(pipeline, writer);
    assert(writer.count() == 3);
}

int main() {
    verify<<<1, 32>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
