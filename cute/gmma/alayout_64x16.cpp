/* demo-meta
{
  "id": "cute.gmma.alayout_64x16",
  "learned": false,
  "title": "GMMA::ALayout_64x16 · 读取 Hopper 寄存器 A 的分布",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "GMMA::ALayout_64x16": "把寄存器 A 的 warpgroup 线程和值映射到 64×16 输入 tile 的元素偏移"
  },
  "knowledge_points": [
    "128 个线程各持有八个值。线程 1 的第一个值偏移为 128，线程 0 的第二个值偏移为 64。"
  ],
  "prerequisites": [
    "cute.layout.size"
  ]
}
*/
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto layout = GMMA::ALayout_64x16{};
    static_assert(size<0>(layout) == 128 && size<1>(layout) == 8);
    static_assert(layout(0, 0) == 0 && layout(1, 0) == 128 && layout(0, 1) == 64);
}
