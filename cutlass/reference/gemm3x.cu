/* demo-meta
{
  "id": "cutlass.reference.gemm3x",
  "learned": false,
  "title": "Gemm3x · 在主机生成 CUTLASS 3.x 的 GEMM 参考值",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Gemm3x": "用 CuTe 布局执行主循环与尾处理. B 按 N×K 读取, 末轴显式传入一个批次, 输出为 M×N×1."
  },
  "knowledge_points": [
    "独立以标量循环核对每个结果, 包含非零 beta."
  ],
  "prerequisites": [
    "cutlass.reference.gett_mainloop_params",
    "cutlass.reference.gett_epilogue_params"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/reference/host/gett.hpp>

int main() {
    using namespace cute;
    namespace ref = cutlass::reference::host;
    float a[]{1,3,2,4}, b[]{5,7,6,8}, c[]{1,2,3,4}, d[4]{};
    auto layout = make_layout(make_shape(_2{}, _2{}, _1{}));
    auto A = make_tensor(a + 0, layout);
    auto B = make_tensor(b + 0, layout);
    auto C = make_tensor(c + 0, layout);
    auto D = make_tensor(d + 0, layout);
    using View = decltype(D);
    ref::GettMainloopParams<float, View, View> loop{A, B};
    ref::GettEpilogueParams<float,float,float,float,View,View> epi{2,3,C,D};
    ref::Gemm3x(loop, epi);
    for (int n = 0; n < 2; ++n)
        for (int m = 0; m < 2; ++m) {
            float dot = a[m] * b[n] + a[m+2] * b[n+2];
            assert(d[m+2*n] == 2 * dot + 3 * c[m+2*n]);
        }
}
