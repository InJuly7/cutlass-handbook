/* demo-meta
{
  "id": "cute.algorithm.vector_mask",
  "learned": false,
  "title": "一次搬 4 个 float 时怎样检查尾部?",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "tags": [
    "lei",
    "vector_mask"
  ],
  "knowledge_points": [
    "Copy_Atom 用 AlignedArray 和 UniversalCopy 把连续 4 个 float 组成对齐的 128 位访问",
    "partition_S 同步切分坐标和数据. 长度须为 4 的倍数, copy_if 每组只检查首坐标"
  ],
  "prerequisites": [
    "cute.algorithm.tiled_copy"
  ],
  "references": [
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy_vectorized.cu#L56-L64",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy_vectorized.cu#L93-L98",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy_vectorized.cu#L38-L46"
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
