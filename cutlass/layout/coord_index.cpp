/* demo-meta
{
  "id": "cutlass.layout.coord_index",
  "learned": false,
  "title": "Coord::Index · 读取坐标每个分量的整数类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Coord::Index": "读取坐标每个分量的整数类型"
  },
  "knowledge_points": [
    "用默认坐标和列主序的步长坐标对照 32 位索引与 64 位步长，包括大于 32 位上限的行距。"
  ],
  "prerequisites": [
    "cutlass.layout.column_major",
    "cutlass.layout.coord_long_index"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    {
        using Coord = cutlass::Coord<2>;
        using Index = Coord::Index;
        static_assert(std::is_same_v<Index, std::int32_t>);
        const Index components[]{-3, 17};
        const Coord coordinate(components);
        assert(coordinate[0] == -3 && coordinate[1] == 17);
    }
    {
        using Coord = cutlass::layout::ColumnMajor::Stride;
        using Index = Coord::Index;
        static_assert(std::is_same_v<Index, std::int64_t>);
        constexpr Index leading = (Index{1} << 32) + 13;
        const Coord stride(leading);
        assert(stride[0] == leading);
    }
}
