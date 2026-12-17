/* demo-meta
{
  "id": "cutlass.reference.gett_mainloop_params",
  "learned": false,
  "title": "GettMainloopParams · 装配主机参考 GEMM 的输入视图",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GettMainloopParams": "持有 A 和 B 的 CuTe 张量视图及累加类型."
  },
  "knowledge_points": [
    "A 的形状是 M×K, B 的形状是 N×K. 核对两个视图的索引."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor",
    "cute.layout.shape_of"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/reference/host/gett.hpp>

int main() {
    using namespace cute;
    float lhs[]{1,2,3,4}, rhs[]{5,6,7,8,9,10};
    auto A = make_tensor(lhs + 0, make_layout(make_shape(_2{}, _2{})));
    auto B = make_tensor(rhs + 0, make_layout(make_shape(_3{}, _2{})));
    cutlass::reference::host::GettMainloopParams<double, decltype(A), decltype(B)> args{A, B};
    assert(args.A(1,1) == 4 && args.B(2,1) == 10);
}
