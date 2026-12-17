/* demo-meta
{
  "id": "cutlass.epilogue.col_broadcast",
  "learned": false,
  "title": "Sm90ColBroadcast · 沿列重复同一个行值",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90ColBroadcast": "把列向量广播到每一列. 步长 (1,0,0) 让 M 轴选择行值, N 轴和批次共用它."
  },
  "knowledge_points": [
    "按当前接口依次给出输入类型、计算类型和步长类型. 第 2 行跨两列都读到 30. 这里只验证参数和布局."
  ],
  "prerequisites": [
    "cute.layout.stride_type",
    "cute.layout.shape",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;

using namespace cutlass::epilogue::fusion;

int main() {
    using Bias = Sm90ColBroadcast<0, Shape<_64,_64,_16>, float, float, Stride<_1,_0,_0>>;
    float v[] = {10,20,30};
    Bias::Arguments args{v, 0.f, {}};
    auto grid = make_layout(make_shape(3, 2, 1), args.dCol);
    assert(args.ptr_col[grid(2, 0, 0)] == 30);
    assert(args.ptr_col[grid(2, 1, 0)] == 30);
}
