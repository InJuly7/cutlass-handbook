/* demo-meta
{
  "id": "cute.tma.create_tma_multicast_mask",
  "learned": false,
  "title": "create_tma_multicast_mask · 从 CTA 布局计算 TMA 多播位掩码",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "create_tma_multicast_mask": "给定 cluster 布局，在固定坐标上沿指定的轴枚举接收 CTA，把每个 rank 映射到一位."
  },
  "knowledge_points": [
    "2×2 cluster 中分别枚举 M 和 N；验证两组接收节点的 rank 位掩码."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.tensor.underscore",
    "cute.tensor.local_tile"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

int main() {
    constexpr auto cluster = make_layout(make_shape(_1{}, _2{}, _2{}, _1{}));
    constexpr auto along_m = make_coord(_0{}, _, _1{}, _0{});
    constexpr auto along_n = make_coord(_0{}, _1{}, _, _0{});
    static_assert(create_tma_multicast_mask(cluster, along_m) == 0b1100);
    static_assert(create_tma_multicast_mask(cluster, along_n) == 0b1010);
}
