/* demo-meta
{
  "id": "cute.util.gcd",
  "learned": false,
  "title": "cute::gcd · 计算公约数选择共用分块粒度",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::gcd": "计算公约数选择共用分块粒度"
  },
  "knowledge_points": [
    "96 和 64 的最大公约数为 32。"
  ],
  "prerequisites": []
}
*/
#include <cute/numeric/math.hpp>
int main() {
    static_assert(cute::gcd(96, 64) == 32);
}
