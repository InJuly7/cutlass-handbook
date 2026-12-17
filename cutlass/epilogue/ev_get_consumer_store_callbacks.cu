/* demo-meta
{
  "id": "cutlass.epilogue.ev_get_consumer_store_callbacks",
  "learned": false,
  "title": "get_consumer_store_callbacks · 生成绑定当前 C 分片的消费回调",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "get_consumer_store_callbacks": "生成绑定当前 C 分片的消费回调"
  },
  "knowledge_points": [
    "消费者工厂保存原源分片的引用. 修改该分片后, 回调仍观察到修改后的值."
  ],
  "prerequisites": [
    "cutlass.epilogue.consumer_store_args",
    "cutlass.epilogue.src_fetch",
    "cutlass.epilogue.empty_consumer_store_callbacks"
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
    auto coord = make_coord(threadIdx.x % 8, threadIdx.x / 8);
    auto residue = make_shape(8, 4);
    auto source = make_tensor<float>(_4{});
    source(0) = float(threadIdx.x + 3);
    source(1) = float(threadIdx.x + 9);
    auto args = fusion::detail::ConsumerStoreArgs{extent, Tile{}, origin, 0, subtile, 0,
        coord, residue, coord, residue, source, int(threadIdx.x)};

    fusion::Sm90SrcFetch<float> src;
    auto hooks = src.get_consumer_store_callbacks<true>(args);
    source(0) = 19.f;
    assert(hooks.tCrC(0) == 19.f && hooks.tCrC(1) == threadIdx.x + 9);
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
