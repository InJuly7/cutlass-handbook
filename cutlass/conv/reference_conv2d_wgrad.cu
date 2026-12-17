/* demo-meta
{
  "id": "cutlass.conv.reference_conv2d_wgrad",
  "learned": false,
  "title": "cutlass::reference::device::Conv2dWgrad · 运行参考二维梯度卷积",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reference::device::Conv2dWgrad": "以输出梯度和输入激活计算二维滤波器梯度。"
  },
  "knowledge_points": [
    "使用 2×3 输入和 1×2 滤波器，验证两个权重梯度的独立点积及 alpha/beta。"
  ],
  "prerequisites": [
    "cutlass.conv.conv2d_size",
    "cutlass.conv.tensor_nhwc",
    "cutlass.runtime.device_allocation",
    "cutlass.layout.tensor_ref",
    "cutlass.gemm.status"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/util/reference/device/convolution.h>
#include <cutlass/util/device_memory.h>

void check(cudaError_t code) { assert(code == cudaSuccess); }

int main() {
    using Layout = cutlass::layout::TensorNHWC;
    cutlass::Tensor4DCoord x{1, 2, 3, 1}, w{1, 1, 2, 1}, y{1, 2, 2, 1};
    cutlass::conv::Conv2dProblemSize p(x, w, {0, 0, 0, 0}, {1, 1}, {1, 1}, y);
    float a[]{1, 2, 3, 4}, b[]{1, 2, 3, 4, 5, 6};
    float residual[2], output[2]{};
    for (float& value : residual) value = 1.0f;
    cutlass::DeviceAllocation<float> buffer_a(sizeof(a) / sizeof(float));
    cutlass::DeviceAllocation<float> buffer_b(sizeof(b) / sizeof(float));
    cutlass::DeviceAllocation<float> buffer_c(2), buffer_d(2);
    check(cudaMemcpy(buffer_a.get(), a, sizeof(a), cudaMemcpyHostToDevice));
    check(cudaMemcpy(buffer_b.get(), b, sizeof(b), cudaMemcpyHostToDevice));
    check(cudaMemcpy(buffer_c.get(), residual, sizeof(residual), cudaMemcpyHostToDevice));

    auto ref_a = cutlass::TensorRef<float, Layout>(buffer_a.get(), Layout::packed(y));
    auto ref_b = cutlass::TensorRef<float, Layout>(buffer_b.get(), Layout::packed(x));
    auto ref_c = cutlass::TensorRef<float, Layout>(buffer_c.get(), Layout::packed(w));
    auto ref_d = cutlass::TensorRef<float, Layout>(buffer_d.get(), Layout::packed(w));
    auto status = cutlass::reference::device::Conv2dWgrad(p, ref_a, ref_b, ref_c, ref_d, 2.f, 1.f);
    assert(status == cutlass::Status::kSuccess);
    check(cudaMemcpy(output, buffer_d.get(), sizeof(output), cudaMemcpyDeviceToHost));
    float expected[]{75, 95};
    for (int i = 0; i < 2; ++i)
        assert(output[i] == expected[i]);
}
