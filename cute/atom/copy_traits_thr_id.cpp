/* demo-meta
{
  "id": "cute.atom.copy_traits_thr_id",
  "learned": false,
  "title": "Copy_Traits::ThrID - 标量复制操作的参与线程数为 1",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Copy_Traits::ThrID": "标量复制操作的参与线程数为 1."
  },
  "knowledge_points": [
    "标量复制操作的参与线程数为 1."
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
    static_assert(size(Copy_Traits::ThrID{}) == 1);
}
