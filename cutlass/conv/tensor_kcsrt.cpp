/* demo-meta
{
  "id": "cutlass.conv.tensor_kcsrt",
  "learned": false,
  "title": "TensorKCSRT · 标记三维卷积滤波器梯度布局",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorKCSRT": "以标签选择嵌套步长 (K,(C,S,R,T),0)，其中 C 连续，最后的坐标兼容批次维。"
  },
  "knowledge_points": [
    "从标签导出步长，核对五维滤波器末元素、相邻 K 和相邻 C 的地址。"
  ],
  "prerequisites": [
    "cutlass.layout.tag_stride_c",
    "cute.layout.make_layout",
    "cute.layout.make_stride",
    "cute.tensor.make_coord"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <cute/tensor.hpp>
#include <cutlass/detail/layout.hpp>

int main() {
    using namespace cute;
    using Stride = cutlass::detail::TagToStrideC_t<cutlass::layout::TensorKCSRT>;
    const auto strides = Stride{120, make_stride(_1{}, int64_t{3}, int64_t{12}, int64_t{60}), _0{}};
    const auto extent = make_shape(2, make_shape(3, 4, 5, 2), 1);
    const auto layout = make_layout(extent, strides);
    assert(layout(make_coord(1, make_coord(2, 3, 4, 1), 0)) == 239);
    assert(layout(make_coord(1, make_coord(0, 0, 0, 0), 0)) == 120);
    assert(layout(make_coord(0, make_coord(1, 0, 0, 0), 0)) == 1);
}
