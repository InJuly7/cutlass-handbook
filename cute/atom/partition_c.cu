/* demo-meta
{
  "id": "cute.atom.partition_c",
  "learned": false,
  "title": "partition_C · 线程持有的输出视图",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "partition_C": "取得线程负责的输出视图"
  },
  "knowledge_points": [
    "每个线程负责 4 个元素, 通过视图写入会改变原存储."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma",
    "cute.atom.get_slice"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});
    cutlass::half_t data[128]{};
    auto c = make_tensor(data + 0, make_shape(_16{}, _8{}));

    auto view = mma.get_slice(0).partition_C(c);
    static_assert(size(view) == 4);
    view(0) = cutlass::half_t(3);
    assert(float(data[0]) == 3);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
