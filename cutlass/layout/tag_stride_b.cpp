/* demo-meta
{
  "id": "cutlass.layout.tag_stride_b",
  "learned": false,
  "title": "TagToStrideB_t · B 的行主序步长",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TagToStrideB_t": "把布局标签转换为 B 在 CuTe 的 (N,K,L) 步长类型."
  },
  "knowledge_points": [
    "使用同一个 3×4 形状, 第 0 轴连续, 另一轴取连续轴的长度作为步长."
  ],
  "prerequisites": [
    "cutlass.layout.make_cute_packed_stride",
    "cute.layout.stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/util/packed_stride.hpp>

using namespace cute;

int main() {
    using Row = cutlass::layout::RowMajor;
    using D = cutlass::gemm::TagToStrideB_t<Row>;
    auto dims = make_shape(3, 4, 2);
    auto step = cutlass::make_cute_packed_stride(D{}, dims);
    auto view = make_layout(dims, step);
    assert(stride<0>(view) == 1);
    assert(stride<1>(view) == 3);
    assert(stride<2>(view) == 12);
}
