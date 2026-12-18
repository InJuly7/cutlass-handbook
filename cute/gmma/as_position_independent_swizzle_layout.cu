/* demo-meta
{
  "id": "cute.gmma.as_position_independent_swizzle_layout",
  "learned": false,
  "title": "as_position_independent_swizzle_layout - 将地址 swizzle 转成元素布局",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "as_position_independent_swizzle_layout": "将带共享内存指针标记的布局转换为以零为起点, 可直接计算元素偏移的布局."
  },
  "knowledge_points": [
    "128B K-major half 布局在第二行的第 0 列偏移为 72, 而普通连续行的偏移为 64."
  ],
  "prerequisites": [
    "cute.arch.layout_k_sw128",
    "cutlass.numeric.half_t",
    "cute.layout.swizzle"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto flagged = GMMA::Layout_K_SW128_Atom<cutlass::half_t>{};
    auto map = as_position_independent_swizzle_layout(flagged);
    assert(map(0, 0) == 0 && map(0, 7) == 7);
    assert(map(1, 0) == 72);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
