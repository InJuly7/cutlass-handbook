/* demo-meta
{
  "id": "cute.layout.filter_zeros",
  "learned": false,
  "title": "filter_zeros · 压缩零步长广播轴",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "filter_zeros": "把零步长轴的长度改为一, 保留层次与其它轴的步长."
  },
  "knowledge_points": [
    "对照原布局中的三倍广播, 核对去除重复坐标后的编号."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.make_stride",
    "cute.layout.shape_of",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

int main() {
    using namespace cute;
    auto original = make_layout(make_shape(_4{}, _3{}, _2{}), make_stride(_1{}, _0{}, _4{}));
    auto compact = filter_zeros(original);
    static_assert(shape(compact) == make_shape(_4{}, _1{}, _2{}));
    static_assert(size(original) == 24 && size(compact) == 8);
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 2; ++k)
            assert(compact(i, 0, k) == original(i, 2, k));
}
