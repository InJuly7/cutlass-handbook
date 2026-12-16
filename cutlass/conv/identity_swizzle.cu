/* demo-meta
{
  "id": "cutlass.conv.identity_swizzle",
  "learned": false,
  "title": "GemmIdentityThreadblockSwizzle · 将网格映射到输出块",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmIdentityThreadblockSwizzle": "从矩阵与分块尺寸得到网格形状. 每个网格维度对应一组块坐标."
  },
  "knowledge_points": [
    "9×5 的输出按 4×4 分块得到 3×2, 第三轴为 1."
  ],
  "prerequisites": [
    "cutlass.layout.gemm_coord"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

using namespace cute;

int main() {
    using Map = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
    auto tiles = Map{}.get_tiled_shape({9,5,8}, {4,4,8}, 1);
    assert(tiles.m() == 3 && tiles.n() == 2 && tiles.k() == 1);
}
