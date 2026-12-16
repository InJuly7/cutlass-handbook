/* demo-meta
{
  "id": "cute.arch.layout_type",
  "learned": false,
  "title": "LayoutType · 共享内存布局的编码",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "LayoutType": "选择 GMMA 描述符采用的地址排列方式."
  },
  "knowledge_points": [
    "B128 对应编码 1, B64 对应 2."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cute/arch/mma_sm90_desc.hpp>

int main() {
    using L = cute::SM90::GMMA::LayoutType;
    static_assert(int(L::B128) == 1 && int(L::B64) == 2);
}
