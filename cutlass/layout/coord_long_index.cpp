/* demo-meta
{
  "id": "cutlass.layout.coord_long_index",
  "learned": false,
  "title": "Coord::LongIndex · 从 stride 坐标取得宽偏移类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Coord::LongIndex": "从 stride 坐标取得宽偏移类型"
  },
  "knowledge_points": [
    "RowMajor 的 Stride 是 Coord。以超过 32 位范围的行距验证 Stride 元素和 LongIndex 均可保留原值。"
  ],
  "prerequisites": [
    "cutlass.layout.row_major_long_index",
    "cute.layout.stride_type"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using Coord = cutlass::layout::RowMajor::Stride;
    using Offset = Coord::LongIndex;
    static_assert(std::is_same_v<Offset, std::int64_t>);
    constexpr Offset leading = (Offset{1} << 32) + 9;
    const Coord stride(leading);
    assert(stride[0] == leading);
}
