/* demo-meta
{
  "id": "cute.util.int_sequence",
  "learned": false,
  "title": "cute::int_sequence - 用类型携带编译期 int 序列",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::int_sequence": "将 int 值包编码为类型, 序列本身不需要运行期数组."
  },
  "knowledge_points": [
    "0,1,2 对应同一个序列类型; 2,1,0 为不同类型."
  ],
  "prerequisites": [
    "cute.layout.index_sequence"
  ]
}
*/
#include <type_traits>
#include <cute/numeric/integer_sequence.hpp>

int main() {
    using Sequence = cute::int_sequence<0, 1, 2>;
    static_assert(std::is_same_v<Sequence, cute::int_sequence<0, 1, 2>>);
    static_assert(!std::is_same_v<Sequence, cute::int_sequence<2, 1, 0>>);
}
