/* demo-meta
{
  "id": "cute.atom.make_tiled_copy_d",
  "learned": false,
  "title": "make_tiled_copy_D · 为新复制原子沿用目标分工",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_tiled_copy_D": "用已有 TiledCopy 的目标线程和值坐标以及原 tile 形状建立新复制计划."
  },
  "knowledge_points": [
    "对具有源、目标不对称分工的矩阵加载, 逐个比较新复制的坐标与参考复制的目标坐标."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_copy",
    "cute.atom.ldsm",
    "cute.atom.partition_s",
    "cute.atom.partition_d",
    "cute.tensor.make_identity_tensor",
    "cute.layout.shape",
    "cute.layout.stride_type"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using H = cutlass::half_t;
    using Load = Copy_Atom<SM75_U32x4_LDSM_N, H>;
    using Move = Copy_Atom<UniversalCopy<H>, H>;
    auto ref = make_tiled_copy(Load{}, Layout<Shape<_8, _4>, Stride<_4, _1>>{},
                               Layout<Shape<_1, _8>>{});
    auto plan = make_tiled_copy_D(Move{}, ref);
    auto coords = make_identity_tensor(make_shape(_8{}, _32{}));
    bool different = false;
    for (int lane = 0; lane < 32; ++lane) {
        auto actual = plan.get_slice(lane).partition_S(coords);
        auto expected = ref.get_slice(lane).partition_D(coords);
        auto other = ref.get_slice(lane).partition_S(coords);
        for (int i = 0; i < size(actual); ++i) {
            assert(actual(i) == expected(i));
            different = different || actual(i) != other(i);
        }
    }
    assert(different);
}
