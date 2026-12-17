/* demo-meta
{
  "id": "cutlass.reference.gett_block_scaling_mainloop_params",
  "learned": false,
  "title": "GettBlockScalingMainloopParams · 给主机参考 GEMM 传入分块缩放",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GettBlockScalingMainloopParams": "按 A、SfA、B、SfB 的顺序传入操作数和缩放视图. 示例按 A 的 M 和 B 的 N 取各自的缩放因子, 在 K 轴广播."
  },
  "knowledge_points": [
    "分别使用 float 操作数和 double 缩放因子, 用标量乘加核对 Gemm3x 写出的每项结果."
  ],
  "prerequisites": [
    "cutlass.reference.gemm3x",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/reference/host/gett.hpp>

int main() {
    using namespace cute;
    namespace ref = cutlass::reference::host;
    float a[]{1, 3, 2, 4}, b[]{5, 7, 6, 8};
    double sa[]{2, 3}, sb[]{4, 5};
    float c[4]{}, d[4]{};
    auto shape = make_shape(_2{}, _2{}, _1{});
    auto data_layout = make_layout(shape);
    auto scale_layout = make_layout(shape, make_stride(_1{}, _0{}, _0{}));
    auto A = make_tensor(a + 0, data_layout);
    auto B = make_tensor(b + 0, data_layout);
    auto SfA = make_tensor(sa + 0, scale_layout);
    auto SfB = make_tensor(sb + 0, scale_layout);
    auto C = make_tensor(c + 0, data_layout);
    auto D = make_tensor(d + 0, data_layout);
    using View = decltype(A);
    using ScaleView = decltype(SfA);
    ref::GettBlockScalingMainloopParams<float, View, ScaleView, View, ScaleView> loop{A, SfA, B, SfB};
    ref::GettEpilogueParams<float,float,float,float,View,View> epi{1,0,C,D};
    assert((loop.A(1,1,0) == 4 && loop.B(0,1,0) == 6));
    assert((loop.SfA(1,0,0) == 3 && loop.SfA(1,1,0) == 3));
    assert((loop.SfB(0,0,0) == 4 && loop.SfB(0,1,0) == 4));
    ref::Gemm3x(loop, epi);
    for (int n = 0; n < 2; ++n)
        for (int m = 0; m < 2; ++m) {
            float dot = a[m] * b[n] + a[m+2] * b[n+2];
            assert(d[m+2*n] == dot * sa[m] * sb[n]);
        }
}
