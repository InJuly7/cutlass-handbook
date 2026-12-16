/* demo-meta
{
  "id": "cute.atom.partition_s",
  "learned": false,
  "title": "get_slice / partition_S · 取出线程对应的源坐标",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "primitives": {
    "get_slice": "按编号选取线程对应的操作对象",
    "partition_S": "将源端分工同样应用到坐标张量"
  },
  "knowledge_points": [
    "对 4×8 坐标只保留列号小于 5 的位置. 同一列的谓词跨行复用, 所有线程共保留 20 个位置."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_copy",
    "cute.tensor.make_identity_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto coords = make_identity_tensor(make_shape(_4{}, _8{}));
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<float>, float>{},
                                make_layout(make_shape(_2{}, _2{})),
                                make_layout(make_shape(_1{}, _1{})));
    int valid = 0;
    for (int t = 0; t < 4; ++t) {
        auto ids = plan.get_slice(t).partition_S(coords);
        auto mask = make_tensor<bool>(make_shape(size<2>(ids)));
        for (int k = 0; k < size(mask); ++k)
            mask(k) = get<1>(ids(0,0,k)) < 5;
        for (int m = 0; m < size<1>(ids); ++m)
            for (int k = 0; k < size(mask); ++k) {
                assert(mask(k) == (get<1>(ids(0,m,k)) < 5));
                valid += mask(k);
            }
    }
    assert(valid == 4 * 5);
}
