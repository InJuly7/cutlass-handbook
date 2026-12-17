/* demo-meta
{
  "id": "cute.arch.umma_layout_type",
  "learned": false,
  "title": "UMMA::LayoutType · 编码 Blackwell 共享布局",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "UMMA::LayoutType": "指定 UMMA 共享存储描述符中用于硬件寻址的布局编码."
  },
  "knowledge_points": [
    "验证无重排、128B 重排及其 BASE32B 变体各自的编码, 同时核对 64B 和 32B 重排."
  ],
  "prerequisites": [
    "cute.arch.layout_type"
  ]
}
*/
#include <cute/arch/mma_sm100_desc.hpp>

int main() {
    using Layout = cute::UMMA::LayoutType;
    static_assert(int(Layout::SWIZZLE_NONE) == 0);
    static_assert(int(Layout::SWIZZLE_128B_BASE32B) == 1);
    static_assert(int(Layout::SWIZZLE_128B) == 2);
    static_assert(int(Layout::SWIZZLE_64B) == 4);
    static_assert(int(Layout::SWIZZLE_32B) == 6);
}
