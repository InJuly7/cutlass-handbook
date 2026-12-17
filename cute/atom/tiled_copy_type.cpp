/* demo-meta
{
  "id": "cute.atom.tiled_copy_type",
  "learned": false,
  "title": "TiledCopy · 把复制计划表示为具名类型",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledCopy": "用复制 atom、线程和值到坐标的布局、tile 形状描述整体复制计划."
  },
  "knowledge_points": [
    "显式构造复制计划, 对照 make_tiled_copy 返回类型, 验证切片覆盖整个 2×2 tile."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_copy",
    "cute.atom.get_slice",
    "cute.atom.partition_s",
    "cute.tensor.make_identity_tensor"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Atom = Copy_Atom<UniversalCopy<int>, int>;
    auto tile = make_shape(_2{}, _2{});
    auto threads = make_layout(tile);
    auto generated = make_tiled_copy(Atom{}, threads, make_layout(_1{}));
    using Plan = decltype(generated);
    using Explicit = TiledCopy<Atom, typename Plan::TiledLayout_TV, typename Plan::Tiler_MN>;
    static_assert(std::is_same_v<Explicit, Plan>);
    auto coords = make_identity_tensor(tile);
    for (int t = 0; t < 4; ++t) {
        auto values = Explicit{}.get_slice(t).partition_S(coords);
        assert(get<0>(values(0)) == t % 2 && get<1>(values(0)) == t / 2);
    }
}
