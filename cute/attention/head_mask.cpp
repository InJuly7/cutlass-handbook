/* demo-meta
{
  "id": "cute.attention.head_mask",
  "learned": false,
  "title": "按 head dimension 屏蔽尾列",
  "standard": "c++17",
  "section": "cute/attention",
  "kind": "host",
  "tags": [
    "flash-attention",
    "head_mask"
  ],
  "knowledge_points": [
    "为 Q 的坐标张量重复 partition_S",
    "沿 K 生成谓词, 同一列在不同序列位置复用"
  ],
  "prerequisites": [
    "cute.algorithm.tiled_copy"
  ],
  "references": [
    "https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_fwd_kernel.h#L224-L259"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto coords = make_identity_tensor(make_shape(_4{}, _8{}));
    // 每线程每次一个元素. 这里 K 的真实长度为 5, 其余三列是填充.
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
