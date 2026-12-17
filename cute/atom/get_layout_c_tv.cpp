/* demo-meta
{
  "id": "cute.atom.get_layout_c_tv",
  "learned": false,
  "title": "get_layoutC_TV · 把线程编号和槽位映射到 C 的偏移",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "get_layoutC_TV": "导出 TiledMMA 对 C 的线程和值布局, 参考偏移以紧凑的 M、N 轴为序."
  },
  "knowledge_points": [
    "一个 warp 的所有槽位与 partition_C 返回的线性索引逐项一致."
  ],
  "prerequisites": [
    "cute.atom.partition_c",
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Atom = MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
    auto mma = make_tiled_mma(Atom{});
    auto layout = mma.get_layoutC_TV();
    auto values = make_tensor<int>(make_shape(_16{}, _8{}));
    for (int i = 0; i < size(values); ++i) values(i) = i;
    static_assert(size<0>(layout) == 32);
    for (int lane = 0; lane < 32; ++lane) {
        auto frag = mma.get_slice(lane).partition_C(values);
        assert(size(frag) == size<1>(layout));
        for (int slot = 0; slot < size(frag); ++slot)
            assert(frag(slot) == layout(lane, slot));
    }
}
