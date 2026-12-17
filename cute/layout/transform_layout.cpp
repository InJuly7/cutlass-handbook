/* demo-meta
{
  "id": "cute.layout.transform_layout",
  "learned": false,
  "title": "transform_layout · 逐模式生成布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "transform_layout": "对各顶层模式调用函数, 并按顺序组合返回的子布局. 双参数重载直接保留额外的模式."
  },
  "knowledge_points": [
    "分别从各轴长度生成步长为 2 的模式, 以及把两个布局逐轴配对并保留未配对的末轴."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.get",
    "cute.layout.rank",
    "cute.layout.size",
    "cute.layout.stride"
  ]
}
*/
#include <cute/layout.hpp>

int main() {
    using namespace cute;
    constexpr auto input = make_shape(_2{}, _3{});
    constexpr auto unary = transform_layout(input, [](auto extent) {
        return make_layout(extent, _2{});
    });
    static_assert(rank(unary) == 2 && unary(_1{}, _2{}) == 6);

    constexpr auto left = make_layout(make_shape(_2{}, _3{}, _4{}),
                                      make_stride(_1{}, _2{}, _6{}));
    constexpr auto right = make_layout(make_shape(_2{}, _3{}),
                                       make_stride(_4{}, _8{}));
    constexpr auto paired = transform_layout(left, right, [](auto a, auto b) {
        return make_layout(size(a), stride(b));
    });
    static_assert(rank(paired) == 3 && paired(_1{}, _2{}, _3{}) == 38);
}
