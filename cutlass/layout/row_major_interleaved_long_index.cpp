/* demo-meta
{
  "id": "cutlass.layout.row_major_interleaved_long_index",
  "learned": false,
  "title": "RowMajorInterleaved::LongIndex · 读取布局线性元素偏移的宽整数类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "RowMajorInterleaved::LongIndex": "读取布局线性元素偏移的宽整数类型"
  },
  "knowledge_points": [
    "用 64 位步长 2³² 验证线性偏移等于交错组的步长加组内偏移 13，并检查布局调用返回 LongIndex。"
  ],
  "prerequisites": [
    "cutlass.layout.row_major_interleaved_index",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using RowMajorInterleaved = cutlass::layout::RowMajorInterleaved<4>;
    using Index = RowMajorInterleaved::Index;
    using Offset = RowMajorInterleaved::LongIndex;
    static_assert(std::is_same_v<Offset, std::int64_t>);
    constexpr Offset wide_step = Offset{1} << 32;
    const RowMajorInterleaved layout(wide_step);
    static_assert(std::is_same_v<decltype(layout(cutlass::MatrixCoord{Index{5}, Index{3}})), Offset>);
    const Offset offset = layout(cutlass::MatrixCoord{Index{5}, Index{3}});
    assert(offset == wide_step + 13);
}
