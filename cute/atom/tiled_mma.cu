/* demo-meta
{
  "id": "cute.atom.tiled_mma",
  "learned": false,
  "title": "TiledMMA - 从返回值推导乘加计划类型",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TiledMMA": "把乘加原子, 线程布局和各轴的排布描述组合成计划类型. make_tiled_mma 返回这个类型的对象."
  },
  "knowledge_points": [
    "显式指定三个模板参数得到的类型与 decltype(make_tiled_mma(...)) 相同.",
    "静态计划可以按类型重新构造. 一个 warp 仍有 32 个线程, 不会因构造对象而启动设备计算."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    using Atom = MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
    auto threads = make_layout(make_shape(_1{}, _1{}, _1{}));
    using Coverage = cute::Tile<_16, _16, _16>;
    using Explicit = TiledMMA<Atom, decltype(threads), Coverage>;
    using Inferred = decltype(make_tiled_mma(Atom{}, threads, Coverage{}));
    static_assert(std::is_same_v<Explicit, Inferred>);
    Inferred plan;
    static_assert(size(plan) == 32);
    assert(size(plan) == blockDim.x);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
