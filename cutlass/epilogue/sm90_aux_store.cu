/* demo-meta
{
  "id": "cutlass.epilogue.sm90_aux_store",
  "learned": false,
  "title": "Sm90AuxStore · 在返回片段的同时写一份辅助输出",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90AuxStore": "在返回片段的同时写一份辅助输出"
  },
  "knowledge_points": [
    "零 stage 的辅助存储节点直接走寄存器到全局内存. 每个 lane 的原输入继续向下传递, 同时写入独立的全局辅助数组."
  ],
  "prerequisites": [
    "cutlass.epilogue.ev_visit",
    "cutlass.epilogue.sm90_partition_for_epilogue",
    "cutlass.epilogue.round_style",
    "cute.layout.stride_type"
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

__global__ void verify(float* output) {
    using Tile = Shape<_8,_4,_16>;
    auto extent = make_shape(8, 4, 32, 1);
    auto origin = make_coord(0, 0, 0, 0);
    auto subtile = make_shape(_8{}, _4{});
    auto tiled = make_tiled_copy(Copy_Atom<UniversalCopy<float>,float>{},
                                make_layout(subtile), make_layout(make_shape(_1{}, _1{})));
    auto coord = make_coord(threadIdx.x % 8, threadIdx.x / 8);
    auto residue = make_shape(8, 4);
    auto source = make_tensor<float>(_4{});
    source(0) = float(threadIdx.x + 3);
    source(1) = float(threadIdx.x + 9);
    auto args = fusion::detail::ConsumerStoreArgs{extent, Tile{}, origin, 0, subtile, tiled,
        coord, residue, coord, residue, source, int(threadIdx.x)};

    using Store = fusion::Sm90AuxStore<0, decltype(subtile), float,
        cutlass::FloatRoundStyle::round_to_nearest, Stride<_1,_8,_32>, void, void>;
    Store::Arguments config{output, {}};
    Store::SharedStorage storage{};
    Store node(config, storage);
    auto consume = node.get_consumer_store_callbacks<true>(args);
    cutlass::Array<float,1> acc{1.f};
    cutlass::Array<float,1> retained{float(threadIdx.x + 7)};
    auto forwarded = consume.visit(acc, 0, 0, 0, retained);
    assert(forwarded[0] == retained[0]);
    consume.end_loop(0, 0);
}

int main() {
    float* output;
    auto status = cudaMallocManaged(&output, 32 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) output[i] = -1;
    verify<<<1, 32>>>(output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) assert(output[i] == i + 7);
    status = cudaFree(output);
    assert(status == cudaSuccess);
}
