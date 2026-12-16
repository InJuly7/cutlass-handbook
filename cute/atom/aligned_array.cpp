/* demo-meta
{
  "id": "cute.atom.aligned_array",
  "learned": false,
  "title": "AlignedArray / copy_if · 一组元素共用一个谓词",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "primitives": {
    "AlignedArray": "固定元素数和对齐要求, 可作为一次向量访问的类型",
    "copy_if": "接受 TiledCopy 时可按访问组设置谓词"
  },
  "knowledge_points": [
    "Copy_Atom 用 AlignedArray 和 UniversalCopy 把连续 4 个 float 组成对齐的 128 位访问",
    "partition_S 同步切分坐标和数据. 长度须为 4 的倍数, copy_if 每组只检查首坐标"
  ],
  "prerequisites": [
    "cute.atom.make_tiled_copy",
    "cute.algorithm.copy_if_partition"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Pack = cutlass::AlignedArray<float, 4>;
    static_assert(sizeof(Pack) == 16 && alignof(Pack) == 16);
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<Pack>, float>{},
                                make_layout(_2{}), make_layout(_4{}));
    alignas(16) float src[16], dst[16]{};
    for (int i = 0; i < 16; ++i) src[i] = i + 1;
    auto shape = make_shape(_16{});
    auto ids = make_identity_tensor(shape);
    constexpr int valid = 12;
    static_assert(valid % 4 == 0);
    for (int t = 0; t < 2; ++t) {
        auto thr = plan.get_thread_slice(t);
        auto x = thr.partition_S(make_tensor(src + 0, shape));
        auto y = thr.partition_D(make_tensor(dst + 0, shape));
        auto coords = thr.partition_S(ids);
        auto mask = make_tensor<bool>(make_shape(size<1>(x)));
        static_assert(size(mask) == 2);
        for (int i = 0; i < size(mask); ++i) {
            int start = get<0>(coords(0, i));
            assert(start == 4 * t + 8 * i);
            mask(i) = start < valid;
        }
        copy_if(plan, mask, x, y);
    }
    for (int i = 0; i < 16; ++i) assert(dst[i] == (i < valid ? src[i] : 0));
}
