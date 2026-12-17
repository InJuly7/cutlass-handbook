/* demo-meta
{
  "id": "cutlass.reference.gett_block_scaling_epilogue_params",
  "learned": false,
  "title": "GettBlockScalingEpilogueParams · 装配分块缩放参考尾处理参数",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GettBlockScalingEpilogueParams": "在参考尾处理中同时绑定 C、D、输出缩放张量 SfD 与全局归一化参数."
  },
  "knowledge_points": [
    "构造分离的 D 和 SfD 视图，验证两者接到不同存储并保留归一化常量."
  ],
  "prerequisites": [
    "cutlass.reference.gett_epilogue_params"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/reference/host/gett.hpp>

int main() {
    float c[]{1.f, 2.f}, d[2]{}, scale[2]{};
    auto ld = cute::make_layout(cute::make_shape(cute::_2{}, cute::_1{}, cute::_1{}));
    auto C = cute::make_tensor(c + 0, ld);
    auto D = cute::make_tensor(d + 0, ld);
    auto SfD = cute::make_tensor(scale + 0, ld);
    using View = decltype(D);
    using Params = cutlass::reference::host::GettBlockScalingEpilogueParams<
        float, float, float, View, View, View, cute::_1>;
    Params args(2.f, 3.f, C, D, SfD, 4.f);
    assert(args.alpha == 2.f && args.beta == 3.f && args.st == 4.f);
    args.D(1, 0, 0) = 5.f;
    args.SfD(1, 0, 0) = 2.f;
    assert(d[1] == 5.f && scale[1] == 2.f);
}
