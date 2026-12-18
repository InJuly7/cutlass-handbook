/* demo-meta
{
  "id": "cute.atom.partition_shape_a",
  "learned": false,
  "title": "partition_shape_A - 预先计算 A 的线程分片形状",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "partition_shape_A": "只给定 TiledMMA 和 A 的逻辑形状, 计算每个线程的 A 子视图形状."
  },
  "knowledge_points": [
    "比较带 3 个 stage 的三维 tile 与实际 partition_A. 逐线程核对形状, K 轴缩短时每线程分片变小."
  ],
  "prerequisites": [
    "cute.atom.partition_a",
    "cute.tensor.make_tensor",
    "cute.layout.shape_of"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    using Atom = MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
    auto mma = make_tiled_mma(Atom{});
    auto dims = make_shape(_16{}, _32{}, _3{});
    auto expected = partition_shape_A(mma, dims);
    auto narrow = partition_shape_A(mma, make_shape(_16{}, _16{}, _3{}));
    static_assert(size(expected) == 48 && size(narrow) == 24);
    auto tensor = make_tensor<cutlass::half_t>(dims);
    for (int lane = 0; lane < 32; ++lane)
        assert(shape(mma.get_slice(lane).partition_A(tensor)) == expected);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
