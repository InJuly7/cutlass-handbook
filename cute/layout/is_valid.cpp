/* demo-meta
{
  "id": "cute.layout.is_valid",
  "learned": false,
  "title": "cute::is_valid - 探测某个表达式能否实例化",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::is_valid": "返回编译期布尔结果. 可以先创建可复用的探测器, 也可以同时传入被探测参数."
  },
  "knowledge_points": [
    "检测有无 stride 成员的两个类型, 并核对单次调用与探测器结果一致."
  ],
  "prerequisites": []
}
*/
#include <cute/util/type_traits.hpp>

struct HasStep {
    int step() const;
};
struct NoStep {};

int main() {
    auto expression = [](auto const& x) -> decltype(x.step()) { return x.step(); };
    auto probe = cute::is_valid(expression);
    static_assert(probe(HasStep{}));
    static_assert(!probe(NoStep{}));
    static_assert(cute::is_valid(expression, HasStep{}));
    static_assert(!cute::is_valid(expression, NoStep{}));
}
