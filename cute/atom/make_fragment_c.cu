/* demo-meta
{
  "id": "cute.atom.make_fragment_c",
  "learned": false,
  "title": "ThrMMA::make_fragment_C · 由输出视图构造累加片段",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ThrMMA::make_fragment_C": "以已分好的输出视图为输入, 创建本线程的私有片段."
  },
  "knowledge_points": [
    "输出视图有 4 个元素, 寄存器片段有同样的元素数. 写片段不会修改输出视图."
  ],
  "prerequisites": [
    "cute.atom.partition_fragment_c",
    "cute.algorithm.fill"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    using H = cutlass::half_t;
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});
    auto x = make_tensor<H>(make_shape(_16{}, _8{}));
    fill(x, H(3));
    auto lane = mma.get_slice(0);
    auto view = lane.partition_C(x);
    auto fragment = lane.make_fragment_C(view);
    static_assert(size(fragment) == 4 && size(fragment) == size(view));
    fragment(0) = H(9);
    assert(float(view(0)) == 3);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
