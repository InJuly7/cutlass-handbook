/* demo-meta
{
  "id": "cutlass.conv.stride_support",
  "learned": false,
  "title": "cutlass::conv::StrideSupport · 选择支持的卷积步长模式",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::conv::StrideSupport": "将任意步长、单位步长或固定步长交给对应的卷积特化。"
  },
  "knowledge_points": [
    "通过模板区分是否允许调用方在运行时决定步长。"
  ],
  "prerequisites": []
}
*/
#include <cutlass/conv/convolution.h>
template <cutlass::conv::StrideSupport Mode>
constexpr bool accepts_runtime_stride() {
    return Mode == cutlass::conv::StrideSupport::kStrided;
}

int main() {
    using Policy = cutlass::conv::StrideSupport;
    static_assert(accepts_runtime_stride<Policy::kStrided>());
    static_assert(!accepts_runtime_stride<Policy::kUnity>());
    static_assert(!accepts_runtime_stride<Policy::kFixed>());
}
