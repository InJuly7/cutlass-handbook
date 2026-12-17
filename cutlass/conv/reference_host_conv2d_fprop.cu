/* demo-meta
{
  "id": "cutlass.conv.reference_host_conv2d_fprop",
  "learned": false,
  "title": "cutlass::reference::host::Conv2dFprop · 在主机端生成前向卷积参考结果",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reference::host::Conv2dFprop": "以输入、滤波器和逻辑卷积问题为参数生成参考输出, 并按 alpha、beta 合并已有输出."
  },
  "knowledge_points": [
    "用 1×1 滤波器验证每个位置的缩放与累加, 主机参考调用不需要启动设备 kernel."
  ],
  "prerequisites": [
    "cutlass.conv.reference_conv2d",
    "cutlass.layout.make_tensor_ref"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/tensor.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/util/reference/host/convolution.h>

int main() {
    using NHWC = cutlass::layout::TensorNHWC;
    cutlass::Tensor4DCoord image{1, 2, 2, 1}, filter{1, 1, 1, 1};
    cutlass::conv::Conv2dProblemSize problem(image, filter, {0, 0, 0, 0}, {1, 1}, {1, 1}, image);
    float x[]{1.f, 2.f, 3.f, 4.f}, weight[]{2.f}, old[]{5.f, 6.f, 7.f, 8.f}, result[4]{};
    auto image_layout = NHWC::packed(image);
    cutlass::reference::host::Conv2dFprop(
        problem, cutlass::make_TensorRef(x, image_layout),
        cutlass::make_TensorRef(weight, NHWC::packed(filter)),
        cutlass::make_TensorRef(old, image_layout),
        cutlass::make_TensorRef(result, image_layout), 1.f, 2.f);
    for (int i = 0; i < 4; ++i) assert(result[i] == 2.f * x[i] + 2.f * old[i]);
}
