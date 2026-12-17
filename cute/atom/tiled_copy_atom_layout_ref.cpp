/* demo-meta
{
  "id": "cute.atom.tiled_copy_atom_layout_ref",
  "learned": false,
  "title": "TiledCopy::AtomLayoutRef · 读取原子参考布局",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledCopy::AtomLayoutRef": "返回原子内部从线程和值到参考元素偏移的 CuTe 布局"
  },
  "knowledge_points": [
    "对同一个 32 线程分块计划，标量原子的参考布局为 1 线程 × 1 值，16 字节原子的参考布局为 1 线程 × 8 个 half_t。"
  ],
  "prerequisites": [
    "cute.atom.make_tiled_copy",
    "cute.atom.tiled_copy_type"
  ]
}
*/
#include <cute/tensor.hpp>

using namespace cute;

template <class TiledCopy>
using Member = typename TiledCopy::AtomLayoutRef;

int main() {
    using Scalar = Copy_Atom<UniversalCopy<cutlass::half_t>, cutlass::half_t>;
    using Vector = Copy_Atom<UniversalCopy<cute::uint128_t>, cutlass::half_t>;
    auto threads = make_layout(make_shape(_8{}, _4{}));
    auto scalar_values = make_layout(make_shape(_1{}, _1{}));
    auto vector_values = make_layout(make_shape(_1{}, _8{}));
    using ScalarPlan = decltype(make_tiled_copy(Scalar{}, threads, scalar_values));
    using VectorPlan = decltype(make_tiled_copy(Vector{}, threads, vector_values));
    using ScalarLayout = Member<ScalarPlan>;
    using VectorLayout = Member<VectorPlan>;
    static_assert(size<0>(ScalarLayout{}) == 1 && size<1>(ScalarLayout{}) == 1);
    static_assert(size<0>(VectorLayout{}) == 1 && size<1>(VectorLayout{}) == 8);
    static_assert(VectorLayout{}(0, 7) == 7);
}
