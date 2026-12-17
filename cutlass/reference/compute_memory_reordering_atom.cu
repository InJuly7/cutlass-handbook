/* demo-meta
{
  "id": "cutlass.reference.compute_memory_reordering_atom",
  "learned": false,
  "title": "cutlass::compute_memory_reordering_atom · 按 MMA 线程布局计算存储重排",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::compute_memory_reordering_atom": "为混合精度矩阵乘构造 warp 粒度的重排 atom, 以便同一线程连续读取其元素."
  },
  "knowledge_points": [
    "核对重排 atom 的地址没有重复或空洞. 沿 K 合并两个 atom 后验证 K 范围加倍."
  ],
  "prerequisites": [
    "cutlass.numeric.bf16",
    "cute.layout.make_layout",
    "cute.layout.cosize",
    "cute.layout.size",
    "cute.layout.make_shape"
  ]
}
*/
#include <array>
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/mixed_dtype_utils.hpp>

template<class Layout>
void check_permutation(Layout layout) {
    std::array<bool, decltype(cute::size(layout))::value> visited{};
    assert(cute::cosize(layout) == cute::size(layout));
    for (int k = 0; k < cute::size<1>(layout); ++k)
        for (int m = 0; m < cute::size<0>(layout); ++m) {
            auto offset = layout(m, k);
            assert(offset >= 0 && offset < static_cast<int>(visited.size()));
            assert(!visited[offset]);
            visited[offset] = true;
        }
}

int main() {
    auto atom = cutlass::compute_memory_reordering_atom<cutlass::bfloat16_t>();
    auto double_k = cute::make_layout(cute::make_shape(cute::_1{}, cute::_2{}));
    auto wider_atom = cutlass::compute_memory_reordering_atom<cutlass::bfloat16_t>(double_k);
    assert(cute::size<0>(wider_atom) == cute::size<0>(atom));
    assert(cute::size<1>(wider_atom) == 2 * cute::size<1>(atom));
    check_permutation(atom);
    check_permutation(wider_atom);
}
