/* demo-meta
{
  "id": "cutlass.layout.affine_rank_n_index",
  "learned": false,
  "title": "AffineRankN::Index · 读取布局的逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "AffineRankN::Index": "读取布局的逻辑坐标类型"
  },
  "knowledge_points": [
    "两个坐标分量采用 32 位索引。用 64 位步长检查所得线性地址。"
  ],
  "prerequisites": [
    "cutlass.layout.affine_rank_n",
    "cutlass.layout.affine_rank_n_tensor_coord"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using AffineRankN = cutlass::layout::AffineRankN<2>;
    using Index = AffineRankN::Index;
    static_assert(std::is_same_v<Index, std::int32_t>);
    constexpr auto leading = std::int64_t{1} << 32;
    const AffineRankN layout(leading, 3);
    const Index coordinates[]{2, 3};
    assert(layout(AffineRankN::TensorCoord(coordinates)) == 2 * leading + 9);
}
