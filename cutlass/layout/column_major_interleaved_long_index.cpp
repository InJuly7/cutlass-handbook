/* demo-meta
{
  "id": "cutlass.layout.column_major_interleaved_long_index",
  "learned": false,
  "title": "ColumnMajorInterleaved::LongIndex · 读取布局线性元素偏移的宽整数类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ColumnMajorInterleaved::LongIndex": "读取布局线性元素偏移的宽整数类型"
  },
  "knowledge_points": [
    "用 64 位步长 2³² 验证线性偏移等于交错组的步长加组内偏移 13，并检查布局调用返回 LongIndex。"
  ],
  "prerequisites": [
    "cutlass.layout.column_major_interleaved_index",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using ColumnMajorInterleaved = cutlass::layout::ColumnMajorInterleaved<4>;
    using Index = ColumnMajorInterleaved::Index;
    using Offset = ColumnMajorInterleaved::LongIndex;
    static_assert(std::is_same_v<Offset, std::int64_t>);
    constexpr Offset wide_step = Offset{1} << 32;
    const ColumnMajorInterleaved layout(wide_step);
    static_assert(std::is_same_v<decltype(layout(cutlass::MatrixCoord{Index{3}, Index{5}})), Offset>);
    const Offset offset = layout(cutlass::MatrixCoord{Index{3}, Index{5}});
    assert(offset == wide_step + 13);
}
