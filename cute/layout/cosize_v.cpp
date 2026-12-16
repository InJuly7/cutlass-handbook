/* demo-meta
{
  "id": "cute.layout.cosize_v",
  "learned": false,
  "title": "cosize_v · 按类型确定存储跨度",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cosize_v": "在编译期读取静态布局的偏移跨度, 可直接用作数组长度."
  },
  "knowledge_points": [
    "2×3 的两行起点相隔 4, 最后一个元素偏移为 6, 总跨度为 7."
  ],
  "prerequisites": [
    "cute.layout.layout",
    "cute.layout.cosize"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using L = cute::Layout<Shape<_2, _3>, Stride<_4, _1>>;
    int storage[cosize_v<L>]{};
    static_assert(cosize_v<L> == cosize(L{}));
    static_assert(sizeof(storage) == 7 * sizeof(int));
}
