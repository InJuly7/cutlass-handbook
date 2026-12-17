/* demo-meta
{
  "id": "cutlass.layout.affine_rank_n_tensor_coord",
  "learned": false,
  "title": "AffineRankN::TensorCoord · 读取逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "AffineRankN::TensorCoord": "取得该布局或张量视图使用的逻辑坐标类型。"
  },
  "knowledge_points": [
    "静态核对 AffineRankN<2> 的 TensorCoord 与其公开的坐标类型一致。"
  ],
  "prerequisites": [
    "cutlass.layout.affine_rank_n"
  ]
}
*/
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using AffineRankN = cutlass::layout::AffineRankN<2>;
    using Coordinate = AffineRankN::TensorCoord;
    static_assert(std::is_same_v<Coordinate, cutlass::Coord<2>>);
}
