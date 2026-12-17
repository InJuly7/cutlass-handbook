/* demo-meta
{
  "id": "cutlass.conv.reference_conv3d_dgrad",
  "learned": false,
  "title": "cutlass::reference::device::Conv3dDgrad · 运行参考三维梯度卷积",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reference::device::Conv3dDgrad": "用输出梯度和滤波器反推输入体素的梯度。"
  },
  "knowledge_points": [
    "将四个输出梯度按不同权重分配到两个输入平面，验证两个平面的结果与 alpha/beta。"
  ],
  "prerequisites": [
    "cutlass.conv.conv3d_size",
    "cutlass.conv.tensor_ndhwc",
    "cutlass.conv.make_coord",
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
    using Layout = cutlass::layout::TensorNDHWC;
    cutlass::Tensor5DCoord x{1, 2, 2, 2, 1}, w{1, 2, 1, 1, 1}, y{1, 1, 2, 2, 1};
    cutlass::conv::Conv3dProblemSize p(x, w,
        cutlass::make_Coord(0, 0, 0), cutlass::make_Coord(1, 1, 1), cutlass::make_Coord(1, 1, 1), y);
    float a[]{1, 2, 3, 4}, b[]{2, 3};
    float residual[8], output[8]{};
    for (float& value : residual) value = 1.0f;
    cutlass::DeviceAllocation<float> buffer_a(sizeof(a) / sizeof(float));
    cutlass::DeviceAllocation<float> buffer_b(sizeof(b) / sizeof(float));
    cutlass::DeviceAllocation<float> buffer_c(8), buffer_d(8);
    check(cudaMemcpy(buffer_a.get(), a, sizeof(a), cudaMemcpyHostToDevice));
    check(cudaMemcpy(buffer_b.get(), b, sizeof(b), cudaMemcpyHostToDevice));
    check(cudaMemcpy(buffer_c.get(), residual, sizeof(residual), cudaMemcpyHostToDevice));

    auto ref_a = cutlass::TensorRef<float, Layout>(buffer_a.get(), Layout::packed(y));
    auto ref_b = cutlass::TensorRef<float, Layout>(buffer_b.get(), Layout::packed(w));
    auto ref_c = cutlass::TensorRef<float, Layout>(buffer_c.get(), Layout::packed(x));
    auto ref_d = cutlass::TensorRef<float, Layout>(buffer_d.get(), Layout::packed(x));
    auto status = cutlass::reference::device::Conv3dDgrad(p, ref_a, ref_b, ref_c, ref_d, 2.f, 1.f);
    assert(status == cutlass::Status::kSuccess);
    check(cudaMemcpy(output, buffer_d.get(), sizeof(output), cudaMemcpyDeviceToHost));
    float expected[]{5, 9, 13, 17, 7, 13, 19, 25};
    for (int i = 0; i < 8; ++i)
        assert(output[i] == expected[i]);
}
