/* demo-meta
{
  "id": "cutlass.reference.gett_epilogue_params",
  "learned": false,
  "title": "GettEpilogueParams · 装配参考 Gemm3x 的尾处理参数",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GettEpilogueParams": "按 TensorC 和 TensorD 持有源、目标张量, 并保存 alpha、beta 两个权重."
  },
  "knowledge_points": [
    "构造非零 alpha 和 beta, 核对参数视图引用各自的内存."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/reference/host/gett.hpp>

int main() {
    using namespace cute;
    float c[]{1,2,3,4}, d[4]{};
    auto layout = make_layout(make_shape(_2{}, _2{}));
    auto C = make_tensor(c + 0, layout);
    auto D = make_tensor(d + 0, layout);
    using View = decltype(D);
    cutlass::reference::host::GettEpilogueParams<float,float,float,float,View,View> args{2,3,C,D};
    assert(args.alpha == 2 && args.beta == 3 && args.C(1,1) == 4);
    args.D(1,1) = 9;
    assert(d[3] == 9 && c[3] == 4);
}
