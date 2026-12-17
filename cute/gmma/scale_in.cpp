/* demo-meta
{
  "id": "cute.gmma.scale_in",
  "learned": false,
  "title": "cute::GMMA::ScaleIn · 为 Hopper GMMA 选择输入的正负号",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::GMMA::ScaleIn": "为 Hopper GMMA 选择输入的正负号"
  },
  "knowledge_points": [
    "同一寄存器输入 GMMA 改变 A 的 ScaleIn 后生成不同的指令类型, 默认值等同于 One."
  ],
  "prerequisites": [
    "cute.gmma.rs_op_selector"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

int main() {
    using H = cutlass::half_t;
    using Tile = cute::Shape<cute::_64, cute::_64, cute::_16>;
    constexpr auto k = cute::GMMA::Major::K;
    constexpr auto one = cute::GMMA::ScaleIn::One;
    constexpr auto neg = cute::GMMA::ScaleIn::Neg;
    using Default = decltype(cute::GMMA::rs_op_selector<H, H, float, Tile>());
    using Positive = decltype(cute::GMMA::rs_op_selector<H, H, float, Tile, k, k, one, one>());
    using Negative = decltype(cute::GMMA::rs_op_selector<H, H, float, Tile, k, k, neg, one>());
    static_assert(std::is_same_v<Default, Positive>);
    static_assert(!std::is_same_v<Positive, Negative>);
}
