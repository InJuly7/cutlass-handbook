/* demo-meta
{
  "id": "cutlass.epilogue.collective.adapter_store_tail",
  "learned": false,
  "title": "Sm90TmaWarpSpecializedAdapter::store_tail · 保留占位读写流水线状态",
  "standard": "c++17",
  "section": "cutlass/epilogue/collective",
  "kind": "cuda",
  "lesson": "primitive",
  "cuda_arch": "sm_90a",
  "primitives": {
    "Sm90TmaWarpSpecializedAdapter::store_tail": "无共享槽适配器的写回收尾接口直接传回读写状态。"
  },
  "knowledge_points": [
    "推进两个状态再收尾，核对返回元组的读写计数。"
  ],
  "prerequisites": [
    "cutlass.epilogue.collective.adapter_load_tail",
    "cutlass.pipeline.pipeline_tma_store"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/detail.hpp>

struct PlainEpilogue {
    struct Params {};
    struct SharedStorage {};
    __device__ explicit PlainEpilogue(const Params&) {}
};

using Sm90TmaWarpSpecializedAdapter = cutlass::epilogue::collective::detail::Sm90TmaWarpSpecializedAdapter<PlainEpilogue>;

__global__ void verify() {
    static_assert(std::is_member_function_pointer_v<decltype(&Sm90TmaWarpSpecializedAdapter::store_tail)>);
    PlainEpilogue::Params params;
    PlainEpilogue::SharedStorage tensors;
    Sm90TmaWarpSpecializedAdapter epilogue(params, tensors);
    Sm90TmaWarpSpecializedAdapter::LoadPipeline::SharedStorage storage;
    Sm90TmaWarpSpecializedAdapter::LoadPipeline load(storage, Sm90TmaWarpSpecializedAdapter::LoadPipeline::Params{});
    Sm90TmaWarpSpecializedAdapter::LoadPipelineState reader;
    ++reader;
    Sm90TmaWarpSpecializedAdapter::StorePipeline store;
    Sm90TmaWarpSpecializedAdapter::StorePipelineState writer;
    ++writer;
    const auto returned = epilogue.store_tail(load, reader, store, writer);
    assert(cute::get<0>(returned).count() == reader.count());
    assert(cute::get<1>(returned).count() == writer.count());
}

int main() {
    verify<<<1, 32>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
