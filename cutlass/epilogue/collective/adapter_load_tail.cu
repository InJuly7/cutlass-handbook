/* demo-meta
{
  "id": "cutlass.epilogue.collective.adapter_load_tail",
  "learned": false,
  "title": "Sm90TmaWarpSpecializedAdapter::load_tail · 保留占位读流水线状态",
  "standard": "c++17",
  "section": "cutlass/epilogue/collective",
  "kind": "cuda",
  "lesson": "primitive",
  "cuda_arch": "sm_90a",
  "primitives": {
    "Sm90TmaWarpSpecializedAdapter::load_tail": "适配器通过无共享槽的读流水线接口接入内核，收尾时按值返回传入状态。"
  },
  "knowledge_points": [
    "核对一个 warp 的每个 lane 收尾前后的状态计数。"
  ],
  "prerequisites": [
    "cutlass.epilogue.collective.sm90_tma_adapter",
    "cutlass.pipeline.pipeline_transaction_async"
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
    static_assert(std::is_member_function_pointer_v<decltype(&Sm90TmaWarpSpecializedAdapter::load_tail)>);
    PlainEpilogue::Params params;
    PlainEpilogue::SharedStorage tensors;
    Sm90TmaWarpSpecializedAdapter epilogue(params, tensors);
    Sm90TmaWarpSpecializedAdapter::LoadPipeline::SharedStorage storage;
    Sm90TmaWarpSpecializedAdapter::LoadPipeline load(storage, Sm90TmaWarpSpecializedAdapter::LoadPipeline::Params{});
    Sm90TmaWarpSpecializedAdapter::LoadPipelineState reader;
    ++reader;
    const auto returned = epilogue.load_tail(load, reader);
    assert(returned.count() == reader.count());
}

int main() {
    verify<<<1, 32>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
