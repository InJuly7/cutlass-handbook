/* demo-meta
{
  "id": "cutlass.conv.mode",
  "learned": false,
  "title": "cutlass::conv::Mode · 选择卷积或互相关模式",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::conv::Mode": "用枚举选择滤波器空间轴的遍历方向. 互相关沿原滤波器顺序读取."
  },
  "knowledge_points": [
    "两个模式标签可在构造问题尺寸时明确区分."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/conv/convolution.h>

using namespace cute;

int main() {
    using Mode = cutlass::conv::Mode;
    static_assert(Mode::kCrossCorrelation != Mode::kConvolution);
}
