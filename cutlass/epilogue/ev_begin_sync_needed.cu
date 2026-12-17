/* demo-meta
{
  "id": "cutlass.epilogue.ev_begin_sync_needed",
  "learned": false,
  "title": "begin_sync_needed · 合并消费回调的开始同步需求",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "begin_sync_needed": "合并消费回调的开始同步需求"
  },
  "knowledge_points": [
    "两个子回调都无需同步时整体返回假. 任一个请求开始后同步时, 组合回调返回真."
  ],
  "prerequisites": [
    "cutlass.epilogue.empty_consumer_store_callbacks",
    "cute.layout.make_tuple"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;
namespace fusion = cutlass::epilogue::fusion;

__global__ void verify() {
    struct AsyncFirst {
        CUTLASS_DEVICE bool begin_sync_needed() const { return true; }
    };
    fusion::EmptyConsumerStoreCallbacks noop{};
    auto base = make_tuple(noop, noop);
    auto mixed = make_tuple(noop, AsyncFirst{});
    fusion::detail::ConsumerStoreCallbacksImpl<decltype(base)> synchronous{base};
    fusion::detail::ConsumerStoreCallbacksImpl<decltype(mixed)> asynchronous{mixed};
    assert(!synchronous.begin_sync_needed());
    assert(asynchronous.begin_sync_needed());
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
