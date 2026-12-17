/* demo-meta
{
  "id": "cutlass.layout.row_major_interleaved_index",
  "learned": false,
  "title": "RowMajorInterleaved::Index · 读取布局的逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "RowMajorInterleaved::Index": "读取布局的逻辑坐标类型"
  },
  "knowledge_points": [
    "两个坐标分量采用 32 位索引。用 64 位步长检查所得线性地址。"
  ],
  "prerequisites": [
    "cutlass.layout.rowmajorinterleaved"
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
    static_assert(std::is_same_v<Index, std::int32_t>);
    constexpr auto leading = std::int64_t{1} << 32;
    const RowMajorInterleaved layout(leading);
    assert(layout({Index{5}, Index{3}}) == leading + 13);
}
