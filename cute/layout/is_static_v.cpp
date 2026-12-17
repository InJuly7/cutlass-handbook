/* demo-meta
{
  "id": "cute.layout.is_static_v",
  "learned": false,
  "title": "is_static_v · 区分布局中的静态和动态参数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_static_v": "测试类型是否继承 CuTe 的静态表示规则. 数值相同的运行期整数仍是动态参数."
  },
  "knowledge_points": [
    "相同形状、不同步长类型得到不同结果, 用 if constexpr 选择静态路径."
  ],
  "prerequisites": [
    "cute.layout.make_layout"
  ]
}
*/
#include <cute/layout.hpp>

template<class L>
constexpr int dispatch(L const&) {
    if constexpr (cute::is_static_v<L>) return 1;
    else return 2;
}

int main() {
    using namespace cute;
    constexpr auto fixed = make_layout(make_shape(_3{}, _4{}), make_stride(_1{}, _3{}));
    constexpr auto mixed = make_layout(make_shape(_3{}, _4{}), make_stride(_1{}, 3));
    static_assert(dispatch(fixed) == 1 && dispatch(mixed) == 2);
    static_assert(fixed(_2{}, _3{}) == mixed(_2{}, _3{}));
}
