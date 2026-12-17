/* demo-meta
{
  "id": "cutlass.epilogue.collective.epilogue_load_tail",
  "learned": false,
  "title": "CollectiveEpilogue::load_tail · 等待 C 侧流水线槽释放",
  "standard": "c++17",
  "section": "cutlass/epilogue/collective",
  "kind": "cuda",
  "lesson": "primitive",
  "cuda_arch": "sm_90a",
  "primitives": {
    "CollectiveEpilogue::load_tail": "结束 C 侧加载前，由选出的 lane 等待读流水线的槽归还，返回原生产者状态。"
  },
  "knowledge_points": [
    "一个 warp 归还已使用的槽，调用收尾接口后核对生产者位置和相位。"
  ],
  "prerequisites": [
    "cutlass.epilogue.collective.epilogue_get_load_pipe_increment",
    "cutlass.pipeline.pipeline_transaction_async",
    "cutlass.pipeline.producer_tail"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;
namespace Epi = cutlass::epilogue::collective;
using Block = Shape<_128, _64, _64>;
using Cluster = Shape<_1, _1, _1>;
using Subtile = Shape<_64, _32>;
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using CollectiveEpilogue = Epi::CollectiveBuilder<cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    Block, Cluster, Subtile, float, float, float, Row, 4, Half, Row, 8,
    cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using Load = CollectiveEpilogue::LoadPipeline;


__global__ void verify() {
    static_assert(std::is_member_function_pointer_v<decltype(&CollectiveEpilogue::load_tail)>);
    alignas(128) __shared__ unsigned char raw[sizeof(CollectiveEpilogue::TensorStorage)];
    alignas(16) __shared__ unsigned char barriers[sizeof(Load::SharedStorage)];
    auto& tensors = *reinterpret_cast<CollectiveEpilogue::TensorStorage*>(raw);
    auto& storage = *reinterpret_cast<Load::SharedStorage*>(barriers);
    CollectiveEpilogue::Params arguments{};
    CollectiveEpilogue epilogue(arguments, tensors);
    Load::Params params;
    params.role = Load::ThreadCategory::ProducerConsumer;
    Load pipeline(storage, params);
    auto writer = cutlass::make_producer_start_state<Load>();
    Load::PipelineState reader;
    __syncwarp();
    if (threadIdx.x == 0) {
        pipeline.producer_acquire(writer);
        pipeline.producer_commit(writer);
        pipeline.consumer_wait(reader);
        pipeline.consumer_release(reader);
    }
    ++writer;
    __syncwarp();
    const auto finished = epilogue.load_tail(pipeline, writer);
    assert(finished.index() == writer.index() && finished.phase() == writer.phase());
}

int main() {
    verify<<<1, 32>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
