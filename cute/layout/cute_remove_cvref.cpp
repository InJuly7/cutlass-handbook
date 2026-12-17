/* demo-meta
{
  "id": "cute.layout.cute_remove_cvref",
  "learned": false,
  "title": "cute::remove_cvref_t · 移除顶层 const 和引用以复用张量元素类型",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::remove_cvref_t": "移除顶层 const 和引用以复用张量元素类型"
  },
  "knowledge_points": [
    "从 const int 引用提取 int。指针的底层 const 保留，因为它不属于被去除的顶层修饰。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cute/util/type_traits.hpp>

int main() {
    static_assert(std::is_same_v<cute::remove_cvref_t<int const&>,int>);
    static_assert(std::is_same_v<cute::remove_cvref_t<int const* const&>,int const*>);
}
