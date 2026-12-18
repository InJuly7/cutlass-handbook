/* demo-meta
{
  "id": "cute.atom.copy_traits",
  "learned": false,
  "title": "Copy_Traits - 复制操作的 traits 类型",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Copy_Traits": "描述复制操作的参与线程, 源位布局和目标位布局. 布局中的值按位计数."
  },
  "knowledge_points": [
    "用复制操作类型实例化 traits. 布局中的线程与位映射分别在后续成员实验观察."
  ],
  "prerequisites": [
    "cute.atom.universal_copy",
    "cute.layout.size"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Traits = Copy_Traits<UniversalCopy<int>>;
    static_assert(std::is_default_constructible_v<Traits>);
}
