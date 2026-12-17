/* demo-meta
{
  "id": "cutlass.layout.affine_rank_2_column_major_index",
  "learned": false,
  "title": "AffineRank2ColumnMajor::Index · 读取布局的逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "AffineRank2ColumnMajor::Index": "读取布局的逻辑坐标类型"
  },
  "knowledge_points": [
    "两个坐标分量采用 32 位索引。用 64 位步长检查所得线性地址。"
  ],
  "prerequisites": [
    "cutlass.layout.affine_rank_2_column_major"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using AffineRank2ColumnMajor = cutlass::layout::AffineRank2ColumnMajor;
    using Index = AffineRank2ColumnMajor::Index;
    static_assert(std::is_same_v<Index, std::int32_t>);
    constexpr auto leading = std::int64_t{1} << 32;
    const AffineRank2ColumnMajor layout(leading);
    assert(layout({Index{2}, Index{3}}) == 3 * leading + 2);
}
