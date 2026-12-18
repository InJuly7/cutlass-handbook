/* demo-meta
{
  "id": "cute.atom.thr_mma",
  "learned": false,
  "title": "cute::ThrMMA - 用具名类型表示 MMA 的线程切片",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::ThrMMA": "把 TiledMMA 与线程坐标绑定为一个对象, 后续可用它划分操作数."
  },
  "knowledge_points": [
    "两个 lane 的 ThrMMA 类型相同, 但切出的输出坐标各自不同."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma",
    "cute.atom.get_slice",
    "cute.atom.partition_c",
    "cute.tensor.make_identity_tensor",
    "cute.atom.sm80_mma"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

__global__ void probe() {
    auto mma = cute::make_tiled_mma(cute::SM80_16x8x16_F16F16F16F16_TN{});
    cute::ThrMMA first = mma.get_slice(0);
    cute::ThrMMA second = mma.get_slice(1);
    static_assert(std::is_same_v<decltype(first), decltype(second)>);
    auto coords = cute::make_identity_tensor(cute::make_shape(cute::_16{}, cute::_8{}));
    auto a = first.partition_C(coords);
    auto b = second.partition_C(coords);
    assert(a(0) != b(0));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
