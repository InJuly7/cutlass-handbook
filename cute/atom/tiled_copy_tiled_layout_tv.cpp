/* demo-meta
{
  "id": "cute.atom.tiled_copy_tiled_layout_tv",
  "learned": false,
  "title": "TiledCopy::TiledLayout_TV · 读取从线程和值到 tile 的布局",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledCopy::TiledLayout_TV": "读取从线程和值到 tile 的布局"
  },
  "knowledge_points": [
    "四条线程各复制两个值。验证 8 对 (线程, 值) 映射到 8 个互不重复的 tile 位置。",
    "32 个线程各复制两个值。比较两个计划的映射可以确认它们采用同一线程和值分工。"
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
    const auto mapping = TiledCopy::TiledLayout_TV{};
    static_assert(size<0>(mapping) == 4 && size<1>(mapping) == 2);
    bool used[8]{};
    for (int thread = 0; thread < 4; ++thread) {
        for (int value = 0; value < 2; ++value) {
            int index = mapping(thread, value);
            assert(index >= 0 && index < 8);
            assert(!used[index]);
            used[index] = true;
        }
    }
    {
        auto threads = make_layout(make_shape(_8{}, _4{}));
        auto values = make_layout(make_shape(_1{}, _2{}));
        auto first = make_tiled_copy(Atom{}, threads, values);
        using FloatAtom = Copy_Atom<UniversalCopy<float>, float>;
        auto second = make_tiled_copy(FloatAtom{}, threads, values);
        using First = decltype(first);
        using Second = decltype(second);
        static_assert(First::TiledLayout_TV{} == Second::TiledLayout_TV{});
        constexpr auto tv = First::TiledLayout_TV{};
        static_assert(size<0>(tv) == 32 && size<1>(tv) == 2);
        static_assert(tv(0, 0) == 0 && tv(0, 1) == 8 && tv(8, 0) == 16);
    }
}
