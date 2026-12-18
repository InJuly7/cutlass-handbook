/* demo-meta
{
  "id": "cute.atom.partition_fragment_b",
  "learned": false,
  "title": "partition_fragment_B - 右输入的私有片段",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "partition_fragment_B": "为当前线程按 B 的分工创建独立片段. 创建时不读取原矩阵的值."
  },
  "knowledge_points": [
    "partition_B 返回原存储的视图, partition_fragment_B 提供 4 个独立元素. 复制后修改片段不会写回原矩阵."
  ],
  "prerequisites": [
    "cute.atom.partition_b",
    "cute.algorithm.copy"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

    using H = cutlass::half_t;
    auto b = make_tensor<H>(make_shape(_8{}, _16{}));
    fill(b, H(3));
    auto thread = mma.get_slice(0);
    auto view = thread.partition_B(b);
    auto frag = thread.partition_fragment_B(b);
    static_assert(size(frag) == 4);
    copy(view, frag);
    assert(float(frag(0)) == 3);
    frag(0) = H(9);
    assert(float(view(0)) == 3);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
