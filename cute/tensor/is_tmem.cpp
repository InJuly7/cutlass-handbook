/* demo-meta
{
  "id": "cute.tensor.is_tmem",
  "learned": false,
  "title": "is_tmem · 识别 TMEM 指针和封装它的迭代器",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_tmem": "识别 TMEM 指针和封装它的迭代器"
  },
  "knowledge_points": [
    "原始 float 指针返回 false。TMEM 指针以及带 iterator 成员类型的包装返回 true。"
  ],
  "prerequisites": [
    "cute.tensor.make_tmem_ptr"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Address = decltype(make_tmem_ptr<float>());
    struct Wrapper { using iterator = Address; };
    static_assert(is_tmem<Address>::value && is_tmem<Wrapper>::value);
    static_assert(!is_tmem<float*>::value);
}
