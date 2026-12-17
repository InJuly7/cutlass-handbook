/* demo-meta
{
  "id": "cutlass.epilogue.scalar_broadcast_ptr_array",
  "learned": false,
  "title": "Sm90ScalarBroadcastPtrArray · 通过指针数组为各组读取标量",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90ScalarBroadcastPtrArray": "通过指针数组为各组读取标量"
  },
  "knowledge_points": [
    "批次 0 和 1 对应不同的标量指针, 每个线程的消费回调把对应标量广播到整个寄存器片段."
  ],
  "prerequisites": [
    "cutlass.epilogue.ev_visit",
    "cutlass.epilogue.scalar_broadcast"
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

    float bank[2]{4.f, 7.f};
    float const* ptrs[2]{bank, bank + 1};
    using Broadcast = fusion::Sm90ScalarBroadcastPtrArray<float>;
    Broadcast::Arguments config{};
    config.scalar_ptr_arrays[0] = ptrs;
    Broadcast::SharedStorage storage{};
    Broadcast leaf(config, storage);
    auto consume = leaf.get_consumer_store_callbacks<true>(args);
    cutlass::Array<float,2> acc{};
    auto out = consume.visit(acc, 0, 0, 0);
    assert(out[0] == bank[threadIdx.x % 2] && out[1] == out[0]);
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
