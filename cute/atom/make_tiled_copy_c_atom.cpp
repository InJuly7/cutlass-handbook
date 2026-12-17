/* demo-meta
{
  "id": "cute.atom.make_tiled_copy_c_atom",
  "learned": false,
  "title": "make_tiled_copy_C_atom · 从 MMA 的 C 布局构造最小复制 tile",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_tiled_copy_C_atom": "从 MMA 的 C 布局构造最小复制 tile"
  },
  "knowledge_points": [
    "用单值复制原子保留每 lane 的首个 C 坐标, 检查覆盖的元素总数少于完整 C 布局."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_copy_c",
    "cute.atom.universal_copy",
    "cute.atom.sm80_mma_f16_f32",
    "cute.atom.partition_s",
    "cute.tensor.make_tensor",
    "cute.atom.tile_size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Atom = Copy_Atom<UniversalCopy<float>, float>;
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>{});
    auto full = make_tiled_copy_C(Atom{}, mma);
    auto subtile = make_tiled_copy_C_atom(Atom{}, mma);
    static_assert(tile_size<0>(full) == 16 && tile_size<1>(full) == 8);
    static_assert(tile_size<0>(subtile) == 8 && tile_size<1>(subtile) == 4);
    float matrix[128];
    for (int i = 0; i < 128; ++i) matrix[i] = i + 1;
    auto tensor = make_tensor(matrix + 0, make_layout(make_shape(_16{}, _8{})));
    for (int lane = 0; lane < 32; ++lane) {
        auto whole = full.get_slice(lane).partition_S(tensor);
        auto small = subtile.get_slice(lane).partition_S(tensor);
        assert(size(small) <= size(whole) && small(0) == whole(0));
    }
}
