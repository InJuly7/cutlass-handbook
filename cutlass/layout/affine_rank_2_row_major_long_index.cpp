/* demo-meta
{
  "id": "cutlass.layout.affine_rank_2_row_major_long_index",
  "learned": false,
  "title": "AffineRank2RowMajor::LongIndex · 读取布局线性元素偏移的宽整数类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "AffineRank2RowMajor::LongIndex": "读取布局线性元素偏移的宽整数类型"
  },
  "knowledge_points": [
    "用 64 位步长 2³² 验证线性偏移等于2 × 行步长 + 3，并检查布局调用返回 LongIndex。"
  ],
  "prerequisites": [
    "cutlass.layout.affine_rank_2_row_major_index",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using AffineRank2RowMajor = cutlass::layout::AffineRank2RowMajor;
    using Index = AffineRank2RowMajor::Index;
    using Offset = AffineRank2RowMajor::LongIndex;
    static_assert(std::is_same_v<Offset, std::int64_t>);
    constexpr Offset wide_step = Offset{1} << 32;
    const AffineRank2RowMajor layout(wide_step);
    static_assert(std::is_same_v<decltype(layout(cutlass::MatrixCoord{Index{2}, Index{3}})), Offset>);
    const Offset offset = layout(cutlass::MatrixCoord{Index{2}, Index{3}});
    assert(offset == 2 * wide_step + 3);
}
