/* demo-meta
{
  "id": "cute.layout.is_tuple",
  "learned": false,
  "title": "is_tuple · 识别支持元组协议的类型",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_tuple": "编译期检测参数类型是否具有元组结构, 可区分单个整数和装有整数的元组."
  },
  "knowledge_points": [
    "无元素和单元素元组均成立, 编译期整数和运行期整数均不成立."
  ],
  "prerequisites": [
    "cute.layout.make_tuple"
  ]
}
*/
#include <cute/layout.hpp>

int main() {
    static_assert(cute::is_tuple<decltype(cute::make_tuple())>::value);
    static_assert(cute::is_tuple<decltype(cute::make_tuple(cute::_3{}))>::value);
    static_assert(!cute::is_tuple<cute::_3>::value);
    static_assert(!cute::is_tuple<int>::value);
}
