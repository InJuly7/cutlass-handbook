/* demo-meta
{
  "id": "cute.util.is_any_of_v",
  "learned": false,
  "title": "is_any_of_v · 查询类型是否属于候选列表",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_any_of_v": "查询类型是否属于候选列表"
  },
  "knowledge_points": [
    "int 命中候选类型, const int 与 int 分别参与比较; 空候选列表返回 false."
  ],
  "prerequisites": []
}
*/
#include <cute/util/type_traits.hpp>

int main() {
    static_assert(cute::is_any_of_v<int, float, int>);
    static_assert(!cute::is_any_of_v<const int, float, int>);
    static_assert(!cute::is_any_of_v<int>);
}
