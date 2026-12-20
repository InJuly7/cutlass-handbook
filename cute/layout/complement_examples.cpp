/* demo-meta
{
  "id": "cute.layout.complement_examples",
  "learned": true,
  "title": "组合 - Complement 与 Concat 的 Warp 搬运布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "FP16/BF16 的 32x16 tile 中, 单线程布局 (8,2):(1,256) 的互补布局为 32:8.",
    "FP32 的 16x16 tile 中, 单线程布局 (4,2):(1,16) 的互补布局为 (4,8):(4,32).",
    "将互补布局与单线程布局通过 make_layout 组合, 验证完整 Thread-Value Layout."
  ],
  "prerequisites": [
    "cute.layout.complement",
    "cute.layout.shape",
    "cute.layout.stride_type"
  ]
}
*/
#include <cute/layout.hpp>

using namespace cute;

int main() {
  {
    constexpr auto A = make_layout(Shape<_32, _16>{}, Stride<_1, _32>{});
    constexpr auto B = make_layout(Shape<_8, _2>{}, Stride<_1, _256>{});
    constexpr auto R = complement(B, size(A));
    constexpr auto C = make_layout(R, B);

    static_assert(R == make_layout(_32{}, _8{}));
    static_assert(C == make_layout(Shape<_32, Shape<_8, _2>>{},
                                   Stride<_8, Stride<_1, _256>>{}));
  }

  {
    constexpr auto A = make_layout(Shape<_16, _16>{}, Stride<_1, _16>{});
    constexpr auto B = make_layout(Shape<_4, _2>{}, Stride<_1, _16>{});
    constexpr auto R = complement(B, size(A));
    constexpr auto C = make_layout(R, B);

    static_assert(R == make_layout(Shape<_4, _8>{}, Stride<_4, _32>{}));
    static_assert(C == make_layout(Shape<Shape<_4, _8>, Shape<_4, _2>>{},
                                   Stride<Stride<_4, _32>, Stride<_1, _16>>{}));
  }
}
