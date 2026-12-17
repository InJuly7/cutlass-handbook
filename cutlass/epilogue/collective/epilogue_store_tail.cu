/* demo-meta
{
  "id": "cutlass.epilogue.collective.epilogue_store_tail",
  "learned": false,
  "title": "CollectiveEpilogue::store_tail · 等待最后一批 TMA 写回",
  "standard": "c++17",
  "section": "cutlass/epilogue/collective",
  "kind": "cuda",
  "lesson": "primitive",
  "cuda_arch": "sm_90a",
  "primitives": {
    "CollectiveEpilogue::store_tail": "等待尾处理流水线中尚未完成的 TMA 写回，并返回读写流水线状态。"
  },
  "knowledge_points": [
    "用一个 warp 写回四个整数。关闭 C/D 共享槽复用，核对收尾返回的槽编号和写回结果。"
  ],
  "prerequisites": [
    "cutlass.epilogue.collective.epilogue_load_tail",
    "cutlass.pipeline.pipeline_tma_store"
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


__global__ void verify(int* output) {
    static_assert(std::is_member_function_pointer_v<decltype(&CollectiveEpilogue::store_tail)>);
    static_assert(!CollectiveEpilogue::DispatchPolicy::ReuseSmemC);
    using Store = CollectiveEpilogue::StorePipeline;
    alignas(128) __shared__ unsigned char raw[sizeof(CollectiveEpilogue::TensorStorage)];
    alignas(16) __shared__ unsigned char barriers[sizeof(Load::SharedStorage)];
    alignas(16) __shared__ int payload[4];
    auto& tensors = *reinterpret_cast<CollectiveEpilogue::TensorStorage*>(raw);
    auto& storage = *reinterpret_cast<Load::SharedStorage*>(barriers);
    CollectiveEpilogue::Params arguments{};
    CollectiveEpilogue epilogue(arguments, tensors);
    Load::Params params;
    Load load(storage, params);
    Store store;
    CollectiveEpilogue::LoadPipelineState reader;
    CollectiveEpilogue::StorePipelineState writer;
    if (threadIdx.x == 0) {
        for (int i = 0; i < 4; ++i) payload[i] = 41 + i;
        cute::tma_store_fence();
        cute::SM90_BULK_COPY_S2G::copy(payload, output, sizeof(payload));
        store.producer_commit(writer);
        ++writer;
        auto states = epilogue.store_tail(load, reader, store, writer);
        assert(cute::get<0>(states).index() == reader.index());
        assert(cute::get<1>(states).index() == writer.index());
    }
}

int main() {
    int* output = nullptr;
    if (cudaMallocManaged(&output, 4 * sizeof(int)) != cudaSuccess) return 1;
    for (int i = 0; i < 4; ++i) output[i] = -1;
    verify<<<1, 32>>>(output);
    const auto status = cudaDeviceSynchronize();
    if (status == cudaSuccess) {
        for (int i = 0; i < 4; ++i) assert(output[i] == 41 + i);
    }
    const auto release = cudaFree(output);
    return status == cudaSuccess && release == cudaSuccess ? 0 : 1;
}
