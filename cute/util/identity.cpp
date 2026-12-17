/* demo-meta
{
  "id": "cute.util.identity",
  "learned": false,
  "title": "cute::identity · 传回输入并保留引用属性",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::identity": "作为默认变换透传原参数，保留原类型和值类别。"
  },
  "knowledge_points": [
    "借助返回的左值引用修改原值，并验证静态整数透传结果。"
  ],
  "prerequisites": [
    "cute.util.forward"
  ]
}
*/
#include <cassert>
#include <cute/algorithm/functional.hpp>

int main() {
    const cute::identity unchanged{};
    int value = 9;
    int& same = unchanged(value);
    same = 4;
    assert(value == 4);
    static_assert(unchanged(7) == 7);
}
