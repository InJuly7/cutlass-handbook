/* demo-meta
{
  "id": "cutlass.epilogue.empty_producer_load_callbacks",
  "learned": false,
  "title": "EmptyProducerLoadCallbacks · 为无需额外读取的访客提供空实现",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "EmptyProducerLoadCallbacks": "为无需额外读取的访客提供空实现"
  },
  "knowledge_points": [
    "调用默认的加载阶段接口, 并检查返回对象使用零个子回调. 实验不发出额外内存事务."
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
    fusion::EmptyProducerLoadCallbacks load_hooks{};
    static_assert(std::is_empty_v<decltype(load_hooks.callbacks_tuple)>);
    __shared__ uint64_t flag;
    load_hooks.step(&flag, 0, 0, 0, false);
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
