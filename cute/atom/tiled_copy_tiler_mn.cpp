/* demo-meta
{
  "id": "cute.atom.tiled_copy_tiler_mn",
  "learned": false,
  "title": "TiledCopy::Tiler_MN · 读取复制 tile 的坐标范围",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledCopy::Tiler_MN": "读取复制 tile 的坐标范围"
  },
  "knowledge_points": [
    "2×2 的线程布局与 2×1 的每线程值布局共同复制 4×2 的坐标区域。"
  ],
  "prerequisites": [
    "cute.atom.tiled_copy_type",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Atom = Copy_Atom<UniversalCopy<int>, int>;
    constexpr auto plan = make_tiled_copy(Atom{},
        make_layout(make_shape(_2{}, _2{})), make_layout(make_shape(_2{}, _1{})));
    using TiledCopy = decltype(plan);
    constexpr auto tiler = TiledCopy::Tiler_MN{};
    static_assert(size<0>(tiler) == 4 && size<1>(tiler) == 2);
}
