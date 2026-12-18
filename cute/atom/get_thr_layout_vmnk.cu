/* demo-meta
{
  "id": "cute.atom.get_thr_layout_vmnk",
  "learned": false,
  "title": "TiledMMA::get_thr_layout_vmnk - 读取 TiledMMA 的四轴线程布局",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TiledMMA::get_thr_layout_vmnk": "读取 TiledMMA 的四轴线程布局"
  },
  "knowledge_points": [
    "检查单个 SM80 MMA atom 对应 V 轴 32 线程, M/N/K 三个复制轴各为 1."
  ],
  "prerequisites": [
    "cute.atom.mma_atom",
    "cute.atom.sm80_mma",
    "cute.atom.make_tiled_mma",
    "cute.layout.rank",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto tiled = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});
    constexpr auto threads = tiled.get_thr_layout_vmnk();
    static_assert(rank(threads) == 4);
    static_assert(size<0>(threads) == 32 && size<1>(threads) == 1);
    static_assert(size<2>(threads) == 1 && size<3>(threads) == 1);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
