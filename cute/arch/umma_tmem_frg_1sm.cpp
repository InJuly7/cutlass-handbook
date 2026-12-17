/* demo-meta
{
  "id": "cute.arch.umma_tmem_frg_1sm",
  "learned": false,
  "title": "UMMA::tmem_frg_1sm · 构造单 SM 的 Tensor Memory 片段类型",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "UMMA::tmem_frg_1sm": "为一个 SM 描述 TMEM 片段的逻辑元素类型、存储类型和布局构造方式"
  },
  "knowledge_points": [
    "把一个逻辑 64×16 的 half_t 片段表示为 TMEM 张量。张量类型保留 half_t 元素类型。"
  ],
  "prerequisites": [
    "cute.tensor.is_tmem",
    "cute.tensor.make_tensor",
    "cute.tensor.value_type"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Tag = UMMA::tmem_frg_1sm<cutlass::half_t, cutlass::half_t>;
    auto shape = make_shape(make_shape(_64{}, _16{}), _1{}, _1{});
    auto fragment = make_tensor<Tag>(shape);
    static_assert(is_tmem<decltype(fragment)>::value);
    static_assert(std::is_same_v<typename decltype(fragment)::value_type, cutlass::half_t>);
    static_assert(size(fragment) == 64 * 16);
}
