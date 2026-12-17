/* demo-meta
{
  "id": "cutlass.layout.tensor_ref_long_index",
  "learned": false,
  "title": "TensorRef::LongIndex · 从张量引用读取布局的宽偏移类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorRef::LongIndex": "从张量引用读取布局的宽偏移类型"
  },
  "knowledge_points": [
    "TensorRef 的 LongIndex 由行主序布局传入。只计算逻辑偏移，用极大行距验证类型传递。"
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
#include <cutlass/layout/matrix.h>
#include <cutlass/tensor_ref.h>

int main() {
    using RowMajor = cutlass::layout::RowMajor;
    using TensorRef = cutlass::TensorRef<int, RowMajor>;
    using Offset = TensorRef::LongIndex;
    static_assert(std::is_same_v<Offset, RowMajor::LongIndex>);
    const Offset leading = Offset{1} << 32;
    TensorRef view(nullptr, RowMajor(leading));
    assert(view.offset(cutlass::MatrixCoord{1, 3}) == leading + 3);
}
