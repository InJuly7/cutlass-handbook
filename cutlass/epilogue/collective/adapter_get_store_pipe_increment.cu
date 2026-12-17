/* demo-meta
{
  "id": "cutlass.epilogue.collective.adapter_get_store_pipe_increment",
  "learned": false,
  "title": "Sm90TmaWarpSpecializedAdapter::get_store_pipe_increment · 读取 Hopper 适配器的写回步进",
  "standard": "c++17",
  "section": "cutlass/epilogue/collective",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90TmaWarpSpecializedAdapter::get_store_pipe_increment": "适配器的占位流水线接口对任意 CTA 形状返回固定步进 1。"
  },
  "knowledge_points": [
    "在编译期核对两个不同 CTA 形状的返回值。"
  ],
  "prerequisites": [
    "cutlass.epilogue.collective.sm90_tma_adapter",
    "cute.layout.shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/detail.hpp>

struct NoSharedEpilogue {
    struct SharedStorage {};
    struct Params {};
};

using Sm90TmaWarpSpecializedAdapter = cutlass::epilogue::collective::detail::Sm90TmaWarpSpecializedAdapter<NoSharedEpilogue>;
using Large = cute::Shape<cute::_128, cute::_64, cute::_64>;
using Small = cute::Shape<cute::_64, cute::_32, cute::_128>;

int main() {
    static_assert(Sm90TmaWarpSpecializedAdapter::get_store_pipe_increment(Large{}) == 1);
    static_assert(Sm90TmaWarpSpecializedAdapter::get_store_pipe_increment(Small{}) == 1);
}
