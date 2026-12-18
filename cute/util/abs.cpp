/* demo-meta
{
  "id": "cute.util.abs",
  "learned": false,
  "title": "cute::abs · 取得标量的绝对值",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::abs": "取得标量的绝对值"
  },
  "knowledge_points": [
    "负数变为正数，非负值保持不变。"
  ],
  "prerequisites": []
}
*/
#include <cute/numeric/math.hpp>
int main() {
    static_assert(cute::abs(-3) == 3);
    static_assert(cute::abs(4u) == 4u);
}
