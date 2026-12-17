/* demo-meta
{
  "id": "cutlass.layout.row_major_long_index",
  "learned": false,
  "title": "RowMajor::LongIndex · 用宽整数保存行主序线性偏移",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "RowMajor::LongIndex": "用宽整数保存行主序线性偏移"
  },
  "knowledge_points": [
    "行和列可以各用 32 位整数，线性元素偏移可超过 32 位。验证带填充行距下的偏移计算。"
  ],
  "prerequisites": [
    "cutlass.layout.row_major",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using RowMajor = cutlass::layout::RowMajor;
    using Offset = RowMajor::LongIndex;
    static_assert(std::is_same_v<Offset, std::int64_t>);

    constexpr Offset leading = Offset{1} << 32;
    const RowMajor layout(leading);
    Offset address = layout(cutlass::MatrixCoord{2, 7});
    assert(address == 2 * leading + 7);
}
