/* demo-meta
{
  "id": "cute.atom.copy_traits_dst_layout",
  "learned": false,
  "title": "Copy_Traits::DstLayout · 32 位 int 的目标布局中每线程负责 32 个 bit",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Copy_Traits::DstLayout": "32 位 int 的目标布局中每线程负责 32 个 bit。"
  },
  "knowledge_points": [
    "32 位 int 的目标布局中每线程负责 32 个 bit。"
  ],
  "prerequisites": [
    "cute.atom.copy_traits"
  ]
}
*/
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Copy_Traits = cute::Copy_Traits<UniversalCopy<int>>;
    static_assert(size<1>(Copy_Traits::DstLayout{}) == 32);
}
