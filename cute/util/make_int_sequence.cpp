/* demo-meta
{
  "id": "cute.util.make_int_sequence",
  "learned": false,
  "title": "make_int_sequence · 核对长度 3 的 int 序列从 0 开始, 长度 0 产生空序列",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_int_sequence": "从编译期长度 N 生成 int 序列 0,1,...,N-1。"
  },
  "knowledge_points": [
    "核对长度 3 的 int 序列从 0 开始, 长度 0 产生空序列."
  ],
  "prerequisites": [
    "cute.util.int_sequence"
  ]
}
*/
#include <cute/numeric/integer_sequence.hpp>
#include <type_traits>

int main() {
    static_assert(std::is_same_v<cute::make_int_sequence<3>, cute::int_sequence<0, 1, 2>>);
    static_assert(std::is_same_v<cute::make_int_sequence<0>, cute::int_sequence<>>);
}
