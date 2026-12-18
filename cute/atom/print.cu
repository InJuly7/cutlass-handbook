/* demo-meta
{
  "id": "cute.atom.print",
  "learned": false,
  "title": "print - 查看乘加布局",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "print": "输出对象的结构信息. 对 TiledMMA 可查看线程布局, 覆盖描述和指令形状."
  },
  "knowledge_points": [
    "输出中的 ThrLayoutVMNK 包含 32 个线程, 指令形状为 16x8x16. 不执行乘加.",
    "只有 lane 0 输出计划, 所有线程核对计划中的线程数."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});
    if (threadIdx.x == 0) print(mma);
    static_assert(size(mma) == 32);
    assert(size(mma) == blockDim.x);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
