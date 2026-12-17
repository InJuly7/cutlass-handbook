/* demo-meta
{
  "id": "cutlass.epilogue.ev_get_producer_load_callbacks",
  "learned": false,
  "title": "get_producer_load_callbacks · 生成针对当前 tile 的加载回调",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "get_producer_load_callbacks": "生成针对当前 tile 的加载回调"
  },
  "knowledge_points": [
    "先构造累加器叶节点的加载参数, 再取回调. 校验它采用无需额外拷贝的空实现."
  ],
  "prerequisites": [
    "cutlass.epilogue.producer_load_args",
    "cutlass.epilogue.empty_producer_load_callbacks",
    "cutlass.epilogue.acc_fetch"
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
    using Tile = Shape<_8,_4,_16>;
    auto extent = make_shape(8, 4, 32, 2);
    auto origin = make_coord(0, 0, 1, int(threadIdx.x % 2));
    auto subtile = make_shape(_8{}, _4{});
    auto args = fusion::detail::ProducerLoadArgs{extent, Tile{}, origin, 0, subtile, int(threadIdx.x)};

    fusion::Sm90AccFetch acc;
    auto hooks = acc.get_producer_load_callbacks(args);
    static_assert(std::is_same_v<decltype(hooks), fusion::EmptyProducerLoadCallbacks>);
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
