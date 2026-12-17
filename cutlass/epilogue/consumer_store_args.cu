/* demo-meta
{
  "id": "cutlass.epilogue.consumer_store_args",
  "learned": false,
  "title": "ConsumerStoreArgs · 传递尾处理消费者所见的坐标和 C 分片",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ConsumerStoreArgs": "传递尾处理消费者所见的坐标和 C 分片"
  },
  "knowledge_points": [
    "核对 tile 内坐标与 lane 对应. 通过参数绑定的 tCrC 写寄存器视图, 原分片随之改变."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor",
    "cute.layout.shape",
    "cute.tensor.make_coord",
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

    assert(get<0>(args.tCcD) == threadIdx.x % 8);
    assert(get<1>(args.tCcD) == threadIdx.x / 8);
    assert(args.tCrC(0) == threadIdx.x + 3);
    args.tCrC(0) += 7;
    assert(source(0) == threadIdx.x + 10);
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
