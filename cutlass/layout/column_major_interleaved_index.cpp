/* demo-meta
{
  "id": "cutlass.layout.column_major_interleaved_index",
  "learned": false,
  "title": "ColumnMajorInterleaved::Index · 读取布局的逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ColumnMajorInterleaved::Index": "读取布局的逻辑坐标类型"
  },
  "knowledge_points": [
    "两个坐标分量采用 32 位索引。用 64 位步长检查所得线性地址。"
  ],
  "prerequisites": [
    "cutlass.layout.columnmajorinterleaved"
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
    static_assert(std::is_same_v<Index, std::int32_t>);
    constexpr auto leading = std::int64_t{1} << 32;
    const ColumnMajorInterleaved layout(leading);
    assert(layout({Index{3}, Index{5}}) == leading + 13);
}
