/* demo-meta
{
  "id": "cute.util.move",
  "learned": false,
  "title": "cute::move · 允许接收方取得资源",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::move": "把表达式转换成右值引用，使移动构造函数可用。"
  },
  "knowledge_points": [
    "从具名所有者初始化另一个所有者，核对指针和存储值已经转移。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <memory>
#include <cute/util/type_traits.hpp>

int main() {
    auto source = std::make_unique<int>(7);
    const auto target = cute::move(source);
    assert(source == nullptr && *target == 7);
}
