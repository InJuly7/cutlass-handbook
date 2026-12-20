/* demo-meta
{
  "id": "cute.layout.composition_examples",
  "learned": true,
  "title": "组合 - Warp 搬运视图与矩阵转置",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "Global Memory 的 (16,16):(1,64) 与嵌套坐标布局复合, 得到 ((4,4),(2,8)):((1,4),(64,128)).",
    "带 padding 的 (16,8):(12,1) 与转置逻辑布局 (8,16):(16,1) 复合, 得到 (8,16):(1,12)."
  ],
  "prerequisites": [
    "cute.layout.composition",
    "cute.layout.shape",
    "cute.layout.stride_type"
  ]
}
*/
#include <cute/layout.hpp>

using namespace cute;

int main() {
    {
        constexpr auto G = make_layout(Shape<_16, _16>{}, Stride<_1, _64>{});
        constexpr auto B = make_layout(Shape<Shape<_4, _4>, Shape<_2, _8>>{}, Stride<Stride<_1, _4>, Stride<_16, _32>>{});
        constexpr auto C = composition(G, B);

        static_assert(C == make_layout(Shape<Shape<_4, _4>, Shape<_2, _8>>{}, Stride<Stride<_1, _4>, Stride<_64, _128>>{}));
    }

    {
        constexpr auto A = make_layout(Shape<_16, _8>{}, Stride<_12, _1>{});
        constexpr auto B = make_layout(Shape<_8, _16>{}, Stride<_16, _1>{});
        constexpr auto C = composition(A, B);

        static_assert(C == make_layout(Shape<_8, _16>{}, Stride<_1, _12>{}));
    }
}
