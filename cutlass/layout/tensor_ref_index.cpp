/* demo-meta
{
  "id": "cutlass.layout.tensor_ref_index",
  "learned": false,
  "title": "TensorRef::Index · 从张量引用取得布局的逻辑索引类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorRef::Index": "从张量引用取得布局的逻辑索引类型"
  },
  "knowledge_points": [
    "TensorRef 保留布局的逻辑行列类型。用宽行距验证元素偏移同时可以超过 32 位。"
  ],
  "prerequisites": [
    "cutlass.layout.tensor_ref",
    "cutlass.layout.row_major_long_index"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/tensor_ref.h>
#include <cutlass/layout/matrix.h>

int main() {
    using Layout = cutlass::layout::RowMajor;
    using TensorRef = cutlass::TensorRef<int, Layout>;
    using Index = TensorRef::Index;
    static_assert(std::is_same_v<Index, Layout::Index>);
    constexpr auto leading = std::int64_t{1} << 32;
    const TensorRef ref(nullptr, Layout(leading));
    assert(ref.offset({Index{2}, Index{3}}) == 2 * leading + 3);
}
