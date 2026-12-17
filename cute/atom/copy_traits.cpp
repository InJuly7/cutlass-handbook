/* demo-meta
{
  "id": "cute.atom.copy_traits",
  "learned": false,
  "title": "Copy_Traits · 查看一次复制的线程数和位布局",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Copy_Traits": "描述复制操作的参与线程、源位布局和目标位布局. 布局中的值按位计数."
  },
  "knowledge_points": [
    "UniversalCopy<int> 由一个线程复制一个 int. 源和目标各有 32 位, 并非 32 个 int."
  ],
  "prerequisites": [
    "cute.atom.universal_copy",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Traits = Copy_Traits<UniversalCopy<int>>;
    static_assert(size(Traits::ThrID{}) == 1);
    static_assert(size<1>(Traits::SrcLayout{}) == 32);
    static_assert(size<1>(Traits::DstLayout{}) == 32);
}
