/* demo-meta
{
  "id": "cute.util.make_seq",
  "learned": false,
  "title": "make_seq · 给定长度 4, 证明简写与同长度的 int 序列生成接口返回同一类型",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_seq": "给定长度 4, 证明简写与同长度的 int 序列生成接口返回同一类型"
  },
  "knowledge_points": [
    "给定长度 4, 证明简写与同长度的 int 序列生成接口返回同一类型."
  ],
  "prerequisites": [
    "cute.util.make_int_sequence"
  ]
}
*/
#include <cute/numeric/integer_sequence.hpp>
#include <type_traits>

int main() {
    static_assert(std::is_same_v<cute::make_seq<4>, cute::make_int_sequence<4>>);
}
