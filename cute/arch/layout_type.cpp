/* demo-meta
{
  "id": "cute.arch.layout_type",
  "learned": false,
  "title": "LayoutType - 共享内存布局的编码",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "LayoutType": "选择 GMMA 描述符采用的地址排列方式."
  },
  "knowledge_points": [
    "INTERLEAVE 对应 0, B128, B64, B32 分别对应 1, 2, 3."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cute/arch/mma_sm90_desc.hpp>

int main() {
    using L = cute::SM90::GMMA::LayoutType;
    static_assert(int(L::INTERLEAVE) == 0 && int(L::B128) == 1);
    static_assert(int(L::B64) == 2 && int(L::B32) == 3);
}
