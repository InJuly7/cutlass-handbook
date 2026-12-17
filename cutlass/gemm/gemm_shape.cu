/* demo-meta
{
  "id": "cutlass.gemm.gemm_shape",
  "learned": false,
  "title": "GemmShape · 静态块的三个轴",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmShape": "把 M,N,K 三个常量编码成分块类型"
  },
  "knowledge_points": [
    "类型中的常量给出 128×64×32 的块形状."
  ],
  "prerequisites": [
    "cutlass.layout.gemm_coord"
  ]
}
*/
#include <cutlass/gemm/gemm.h>

int main() {
    using Tile = cutlass::gemm::GemmShape<128, 64, 32>;
    static_assert(Tile::kM == 128 && Tile::kN == 64 && Tile::kK == 32);
}
