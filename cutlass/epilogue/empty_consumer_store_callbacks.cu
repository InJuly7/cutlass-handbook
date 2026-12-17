/* demo-meta
{
  "id": "cutlass.epilogue.empty_consumer_store_callbacks",
  "learned": false,
  "title": "EmptyConsumerStoreCallbacks · 为消费者生命周期提供空实现",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "EmptyConsumerStoreCallbacks": "为消费者生命周期提供空实现"
  },
  "knowledge_points": [
    "派生一个只携带输出标记的回调对象. 继承的循环钩子可以调用, 标记保持原值."
  ],
  "prerequisites": [],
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
    struct Skip : fusion::EmptyConsumerStoreCallbacks {
        int marker;
    };
    Skip out{{}, 13};
    out.end();
    assert(out.marker == 13);
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
