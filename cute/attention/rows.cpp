/* demo-meta
{
  "id": "cute.attention.rows",
  "learned": false,
  "title": "不搬数据地拆分 MMA 累加器",
  "standard": "c++17",
  "section": "cute/attention",
  "kind": "host",
  "tags": [
    "flash-attention",
    "rows"
  ],
  "knowledge_points": [
    "logical_divide 把长度 4 的首维拆成两个 2",
    "make_layout 分别组合行列, 注意原首维的低位给列"
  ],
  "prerequisites": [
    "cute.atom.mma"
  ],
  "references": [
    "https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/utils.h#L186-L194"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto acc = make_layout(make_shape(_4{}, _2{}, _3{}));
    auto parts = logical_divide(acc, Shape<_2>{});
    auto rows = make_layout(get<0,1>(parts), get<1>(parts));
    auto cols = make_layout(get<0,0>(parts), get<2>(parts));
    auto view = make_layout(rows, cols);
    static_assert(size<0>(view) == 4 && size<1>(view) == 6);
    // 单线程的局部行列, 不是整张注意力矩阵的全局坐标.
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 6; ++c)
            assert(view(r,c) == acc(2*(r%2) + c%2, r/2, c/2));
}
