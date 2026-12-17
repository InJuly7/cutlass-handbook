/* demo-meta
{
  "id": "cute.tensor.is_underscore",
  "learned": false,
  "title": "is_underscore · 在编译期识别布局通配符",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_underscore": "在编译期识别布局通配符"
  },
  "knowledge_points": [
    "验证下划线可用于保留模式。普通整数常量 0 和普通运行期 int 都不会被判定为通配符。"
  ],
  "prerequisites": [
    "cute.tensor.underscore"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    static_assert(is_underscore<std::remove_cv_t<decltype(_)>>::value);
    static_assert(!is_underscore<_0>::value && !is_underscore<int>::value);
}
