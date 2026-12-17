/* demo-meta
{
  "id": "cutlass.layout.affine_rank_n_long_index",
  "learned": false,
  "title": "AffineRankN::LongIndex · 读取布局线性元素偏移的宽整数类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "AffineRankN::LongIndex": "读取布局线性元素偏移的宽整数类型"
  },
  "knowledge_points": [
    "用 64 位步长 2³² 验证线性偏移等于2 × 第一轴步长 + 9，并检查布局调用返回 LongIndex。"
  ],
  "prerequisites": [
    "cutlass.layout.affine_rank_n_index"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using AffineRankN = cutlass::layout::AffineRankN<2>;
    using Index = AffineRankN::Index;
    using Offset = AffineRankN::LongIndex;
    static_assert(std::is_same_v<Offset, std::int64_t>);
    constexpr Offset wide_step = Offset{1} << 32;
    const AffineRankN layout(wide_step, 3);
    const Index coordinates[]{2, 3};
    static_assert(std::is_same_v<decltype(layout(AffineRankN::TensorCoord(coordinates))), Offset>);
    const Offset offset = layout(AffineRankN::TensorCoord(coordinates));
    assert(offset == 2 * wide_step + 9);
}
