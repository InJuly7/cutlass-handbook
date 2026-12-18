/* demo-meta
{
  "id": "cute.atom.tidfrg_d",
  "learned": false,
  "title": "TiledCopy::tidfrg_D · 将目标布局转成线程和片段坐标",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledCopy::tidfrg_D": "把目标布局分为逻辑线程、每线程的片段和值及剩余 tile 坐标。"
  },
  "knowledge_points": [
    "对 4 线程每线程 2 元素的复制计划，用 16 个目标元素验证两个 tile 中的全部线程和值偏移。"
  ],
  "prerequisites": [
    "cute.atom.make_tiled_copy",
    "cute.atom.partition_d",
    "cute.atom.tiled_copy_type"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    const auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>, int>{},
                                      make_layout(_4{}), make_layout(_2{}));
    const auto layout = make_layout(_16{});
    using TiledCopy = decltype(plan);
    const auto mapping = TiledCopy::tidfrg_D(layout);
    static_assert(size<0>(mapping) == 4);
    static_assert(size<1>(mapping) == 2);
    static_assert(size<2>(mapping) == 2);
    for (int tile = 0; tile < 2; ++tile)
        for (int thread = 0; thread < 4; ++thread)
            for (int val = 0; val < 2; ++val)
                assert(mapping(thread, val, tile) == 8 * tile + 2 * thread + val);
}
