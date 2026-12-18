/* demo-meta
{
  "id": "cute.tensor.uint128",
  "learned": false,
  "title": "uint128_t - 128 位访问单位",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "uint128_t": "提供 128 位无符号整数类型, 可以表示一组连续数据的访问宽度"
  },
  "knowledge_points": [
    "一个 128 位整数占 16 字节."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    static_assert(sizeof(cute::uint128_t) == 16);
}
