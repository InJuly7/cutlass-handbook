/* demo-meta
{
  "id": "cute.atom.retile_s",
  "learned": false,
  "title": "retile_S - 用复制源的索引查看寄存器",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "retile_S": "把已有片段重解释为复制操作的源视图, 保留底层存储."
  },
  "knowledge_points": [
    "通过源视图清零后原片段也为零, 输出矩阵仍是原值. retile_S 没有写出数据."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_copy_c",
    "cute.algorithm.clear"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

    using H = cutlass::half_t;
    auto plan = make_tiled_copy_C(Copy_Atom<UniversalCopy<int>, H>{}, mma);
    auto c = make_tensor<H>(make_shape(_16{}, _8{}));
    fill(c, H(5));
    auto regs = mma.get_slice(0).partition_fragment_C(c);
    fill(regs, H(3));
    auto src = plan.get_slice(0).retile_S(regs);
    static_assert(size(src) == size(regs));
    assert(float(src(0)) == 3);
    clear(src);
    for (int i = 0; i < size(regs); ++i) assert(float(regs(i)) == 0);
    assert(float(c(0)) == 5);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
