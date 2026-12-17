/* demo-meta
{
  "id": "cutlass.gemm.batched_swizzle",
  "learned": false,
  "title": "GemmBatchedIdentityThreadblockSwizzle · 从矩阵尺寸得到块网格",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmBatchedIdentityThreadblockSwizzle": "沿行列方向向上取整, 用第三个坐标表示批次."
  },
  "knowledge_points": [
    "用 4×4 的块处理 9×5 矩阵, 两个批次需要 3×2×2 个块."
  ],
  "prerequisites": [
    "cutlass.layout.gemm_coord"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

int main() {
    using Grid = cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle;
    auto shape = Grid::get_tiled_shape({9,5,8}, {4,4,8}, 2);
    assert(shape.m() == 3 && shape.n() == 2 && shape.k() == 2);
}
