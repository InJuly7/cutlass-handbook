/* demo-meta
{
  "id": "cutlass.conv.reference_conv2d",
  "learned": false,
  "title": "cutlass::reference::device::Conv2d · 运行可核对的二维卷积",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reference::device::Conv2d": "按卷积算子选择设备参考实现, 接收输入、滤波器和两个输出引用及缩放因子."
  },
  "knowledge_points": [
    "对同一个非对称滤波器比较互相关和翻转卷积的输出, 同时验证 alpha 与 beta."
  ],
  "prerequisites": [
    "cutlass.conv.conv2d_size",
    "cutlass.conv.tensor_nhwc",
    "cutlass.conv.operator",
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
    using NHWC = cutlass::layout::TensorNHWC;
    using Mode = cutlass::conv::Mode;
    using Op = cutlass::conv::Operator;
    cutlass::Tensor4DCoord input_size{1, 3, 3, 1}, filter_size{1, 2, 2, 1};
    cutlass::Tensor4DCoord output_size{1, 2, 2, 1};
    cutlass::conv::Conv2dProblemSize problem(
        input_size, filter_size, {0, 0, 0, 0}, {1, 1}, {1, 1}, output_size);

    float input[]{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f};
    float filter[]{1.f, 0.f, 0.f, -1.f};
    float residual[]{5.f, 5.f, 5.f, 5.f};
    cutlass::DeviceAllocation<float> a(9), b(4), c(4), d(4);
    check(cudaMemcpy(a.get(), input, sizeof(input), cudaMemcpyHostToDevice));
    check(cudaMemcpy(b.get(), filter, sizeof(filter), cudaMemcpyHostToDevice));
    check(cudaMemcpy(c.get(), residual, sizeof(residual), cudaMemcpyHostToDevice));

    auto ref_a = cutlass::TensorRef<float, NHWC>(a.get(), NHWC::packed(input_size));
    auto ref_b = cutlass::TensorRef<float, NHWC>(b.get(), NHWC::packed(filter_size));
    auto ref_c = cutlass::TensorRef<float, NHWC>(c.get(), NHWC::packed(output_size));
    auto ref_d = cutlass::TensorRef<float, NHWC>(d.get(), NHWC::packed(output_size));
    for (Mode mode : {Mode::kCrossCorrelation, Mode::kConvolution}) {
        problem.mode = mode;
        auto status = cutlass::reference::device::Conv2d(
            Op::kFprop, problem, ref_a, ref_b, ref_c, ref_d, 2.f, 1.f);
        assert(status == cutlass::Status::kSuccess);
        check(cudaDeviceSynchronize());
        float values[4];
        check(cudaMemcpy(values, d.get(), sizeof(values), cudaMemcpyDeviceToHost));
        float expected = mode == Mode::kCrossCorrelation ? -3.f : 13.f;
        for (float x : values) assert(x == expected);
    }
}
