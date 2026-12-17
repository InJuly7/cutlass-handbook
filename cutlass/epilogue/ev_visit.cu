/* demo-meta
{
  "id": "cutlass.epilogue.ev_visit",
  "learned": false,
  "title": "visit · 把累加器片段和 C 片段交给消费回调",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "visit": "把累加器片段和 C 片段交给消费回调"
  },
  "knowledge_points": [
    "同一份累加器片段分别送入两个叶节点. 累加器叶返回原值, C 叶返回由 consumer 参数绑定的 C 片段."
  ],
  "prerequisites": [
    "cutlass.epilogue.ev_get_consumer_store_callbacks",
    "cutlass.epilogue.acc_fetch",
    "cutlass.numeric.array"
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

    fusion::Sm90AccFetch acc;
    fusion::Sm90SrcFetch<float> src;
    auto from_acc = acc.get_consumer_store_callbacks<true>(args);
    auto from_src = src.get_consumer_store_callbacks<true>(args);
    cutlass::Array<float,2> partial{1.f, 2.f};
    auto a = from_acc.visit(partial, 0, 0, 0);
    auto c = from_src.visit(partial, 0, 0, 0);
    assert(a[0] == 1.f && a[1] == 2.f);
    assert(c[0] == threadIdx.x + 3 && c[1] == threadIdx.x + 9);
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
