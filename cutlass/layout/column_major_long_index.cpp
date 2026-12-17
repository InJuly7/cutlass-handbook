/* demo-meta
{
  "id": "cutlass.layout.column_major_long_index",
  "learned": false,
  "title": "ColumnMajor::LongIndex · 读取布局线性元素偏移的宽整数类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ColumnMajor::LongIndex": "读取布局线性元素偏移的宽整数类型"
  },
  "knowledge_points": [
    "用 64 位步长 2³² 验证线性偏移等于3 × 列距 + 2，并检查布局调用返回 LongIndex。"
  ],
  "prerequisites": [
    "cutlass.layout.column_major_index",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using ColumnMajor = cutlass::layout::ColumnMajor;
    using Index = ColumnMajor::Index;
    using Offset = ColumnMajor::LongIndex;
    static_assert(std::is_same_v<Offset, std::int64_t>);
    constexpr Offset wide_step = Offset{1} << 32;
    const ColumnMajor layout(wide_step);
    static_assert(std::is_same_v<decltype(layout(cutlass::MatrixCoord{Index{2}, Index{3}})), Offset>);
    const Offset offset = layout(cutlass::MatrixCoord{Index{2}, Index{3}});
    assert(offset == 3 * wide_step + 2);
}
