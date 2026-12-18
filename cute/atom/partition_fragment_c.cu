/* demo-meta
{
  "id": "cute.atom.partition_fragment_c",
  "learned": false,
  "title": "partition_fragment_C - 私有输出片段",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "partition_fragment_C": "创建该线程独立的输出片段"
  },
  "knowledge_points": [
    "修改线程持有的 4 元素片段, 原存储保持不变."
  ],
  "prerequisites": [
    "cute.atom.partition_c"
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

    auto regs = mma.get_slice(0).partition_fragment_C(c);
    static_assert(size(regs) == 4);
    regs(0) = cutlass::half_t(3);
    assert(float(regs(0)) == 3 && float(data[0]) == 0);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
