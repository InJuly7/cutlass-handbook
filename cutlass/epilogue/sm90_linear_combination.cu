/* demo-meta
{
  "id": "cutlass.epilogue.sm90_linear_combination",
  "learned": false,
  "title": "Sm90LinearCombination · 用访客树计算 alpha × acc + beta × C",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90LinearCombination": "用访客树计算 alpha × acc + beta × C"
  },
  "knowledge_points": [
    "累加器两项为 4 和 10, C 片段按 lane 变化. 令 alpha=0.5、beta=3, 核对两个输出."
  ],
  "prerequisites": [
    "cutlass.epilogue.ev_visit",
    "cutlass.epilogue.sm90_evt",
    "cutlass.epilogue.scalar_broadcast",
    "cutlass.epilogue.underlying"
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

template<typename Tree>
__global__ void verify(CUTE_GRID_CONSTANT typename Tree::Params const params) {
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

    typename Tree::SharedStorage storage{};
    Tree tree(params, storage);
    auto consume = tree.template get_consumer_store_callbacks<true>(args);
    cutlass::Array<float,2> acc{4.f, 10.f};
    auto out = consume.visit(acc, 0, 0, 0);
    assert(out[0] == 2 + 3 * (threadIdx.x + 3));
    assert(out[1] == 5 + 3 * (threadIdx.x + 9));
}

int main() {
    using Tree = fusion::Sm90LinearCombination<float, float>;
    Tree::Arguments input{{{3.f}, {}, {}}, {}, {{{0.5f}, {}, {}}, {}, {}}, {}};
    const auto params = Tree::to_underlying_arguments(make_shape(8, 4, 32, 2), input, nullptr);
    verify<Tree><<<1, 32>>>(params);
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
