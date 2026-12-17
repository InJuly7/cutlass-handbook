/* demo-meta
{
  "id": "cutlass.layout.pitch_linear_long_index",
  "learned": false,
  "title": "PitchLinear::LongIndex · 读取布局线性元素偏移的宽整数类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "PitchLinear::LongIndex": "读取布局线性元素偏移的宽整数类型"
  },
  "knowledge_points": [
    "用 64 位步长 2³² 验证线性偏移等于3 × pitch + 2，并检查布局调用返回 LongIndex。"
  ],
  "prerequisites": [
    "cutlass.layout.pitch_linear_index",
    "cutlass.layout.pitch_linear_coord"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/layout/pitch_linear.h>

int main() {
    using PitchLinear = cutlass::layout::PitchLinear;
    using Index = PitchLinear::Index;
    using Offset = PitchLinear::LongIndex;
    static_assert(std::is_same_v<Offset, std::int64_t>);
    constexpr Offset wide_step = Offset{1} << 32;
    const PitchLinear layout(wide_step);
    static_assert(std::is_same_v<decltype(layout(cutlass::PitchLinearCoord{Index{2}, Index{3}})), Offset>);
    const Offset offset = layout(cutlass::PitchLinearCoord{Index{2}, Index{3}});
    assert(offset == 3 * wide_step + 2);
}
