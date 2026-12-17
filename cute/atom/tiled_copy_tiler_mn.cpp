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
    "2×2 的线程布局与 2×1 的每线程值布局共同复制 4×2 的坐标区域。",
    "同一个 32 线程布局配合 (1,1) 和 (1,2) 两种每线程值布局，分别覆盖 (8,4) 和 (8,8)。"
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
    {
        auto threads = make_layout(make_shape(_8{}, _4{}));
        auto scalar = make_tiled_copy(Atom{}, threads, make_layout(make_shape(_1{}, _1{})));
        auto vector = make_tiled_copy(Atom{}, threads, make_layout(make_shape(_1{}, _2{})));
        using ScalarPlan = decltype(scalar);
        using VectorPlan = decltype(vector);
        static_assert(size<0>(ScalarPlan::Tiler_MN{}) == 8 && size<1>(ScalarPlan::Tiler_MN{}) == 4);
        static_assert(size<0>(VectorPlan::Tiler_MN{}) == 8 && size<1>(VectorPlan::Tiler_MN{}) == 8);
    }
}
