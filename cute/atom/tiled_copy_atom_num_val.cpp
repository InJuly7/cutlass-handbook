/* demo-meta
{
  "id": "cute.atom.tiled_copy_atom_num_val",
  "learned": false,
  "title": "TiledCopy::AtomNumVal · 读取原子的参考布局的值轴长度",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledCopy::AtomNumVal": "从复制原子的参考布局取得参考布局的值轴长度，用静态整数类型表示"
  },
  "knowledge_points": [
    "参考布局的值数由操作宽度和元素类型确定。标量原子对应 1 个 half_t，16 字节原子对应 8 个。"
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
using Member = typename TiledCopy::AtomNumVal;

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
    static_assert(ScalarCount{} == 1 && VectorCount{} == 8);
}
