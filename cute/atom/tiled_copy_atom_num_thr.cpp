/* demo-meta
{
  "id": "cute.atom.tiled_copy_atom_num_thr",
  "learned": false,
  "title": "TiledCopy::AtomNumThr · 读取原子的参与线程数",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledCopy::AtomNumThr": "从复制原子的参考布局取得参与线程数，用静态整数类型表示"
  },
  "knowledge_points": [
    "标量和 16 字节原子各由一个逻辑线程执行。组织成 32 线程的分块计划后，每个原子的线程数仍为 1。"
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
using Member = typename TiledCopy::AtomNumThr;

int main() {
    using Scalar = Copy_Atom<UniversalCopy<cutlass::half_t>, cutlass::half_t>;
    using Vector = Copy_Atom<UniversalCopy<cute::uint128_t>, cutlass::half_t>;
    auto threads = make_layout(make_shape(_8{}, _4{}));
    auto scalar_values = make_layout(make_shape(_1{}, _1{}));
    auto vector_values = make_layout(make_shape(_1{}, _8{}));
    using ScalarPlan = decltype(make_tiled_copy(Scalar{}, threads, scalar_values));
    using VectorPlan = decltype(make_tiled_copy(Vector{}, threads, vector_values));
    using ScalarCount = Member<ScalarPlan>;
    using VectorCount = Member<VectorPlan>;
    static_assert(ScalarCount{} == 1 && VectorCount{} == 1);
    static_assert(size(ScalarPlan{}) == 32 && size(VectorPlan{}) == 32);
}
