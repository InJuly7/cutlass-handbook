/* demo-meta
{
  "id": "cutlass.reference.dequantize",
  "learned": false,
  "title": "cutlass::dequantize · 按分组 scale 和零偏反量化",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::dequantize": "沿 K 轴按组广播 scale 与零偏, 对每个元素计算量化值乘 scale 再加零偏."
  },
  "knowledge_points": [
    "两个输入行各含两个 K 分组. 检查 INT4 值、跨列的组广播和每行不同的 scale 与零偏."
  ],
  "prerequisites": [
    "cutlass.numeric.int4",
    "cutlass.numeric.array",
    "cute.layout.make_layout",
    "cute.layout.make_stride",
    "cute.tensor.data",
    "cutlass.runtime.device_allocation"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/mixed_dtype_utils.hpp>

void check(cudaError_t code) { assert(code == cudaSuccess); }

int main() {
    using Input = cutlass::Array<cutlass::int4b_t, 8>;
    Input packed{};
    const int samples[]{1, -2, 3, 0, -1, 2, 1, 3};
    for (int i = 0; i < 8; ++i) packed[i] = cutlass::int4b_t(samples[i]);

    cutlass::DeviceAllocation<Input> input(1);
    cutlass::DeviceAllocation<float> scale(4), zero(4), output(8);
    float factors[]{2.f, 3.f, 4.f, -1.f};
    float offsets[]{1.f, -2.f, 5.f, 0.f};
    check(cudaMemcpy(input.get(), &packed, sizeof(packed), cudaMemcpyHostToDevice));
    check(cudaMemcpy(scale.get(), factors, sizeof(factors), cudaMemcpyHostToDevice));
    check(cudaMemcpy(zero.get(), offsets, sizeof(offsets), cudaMemcpyHostToDevice));

    auto operand = cute::make_layout(cute::make_shape(2, 4, 1), cute::make_stride(4, 1, 8));
    auto groups = cute::make_layout(cute::make_shape(2, 2, 1), cute::make_stride(2, 1, 4));
    cudaStream_t stream = nullptr;
    cutlass::dequantize(output.get(), reinterpret_cast<cutlass::int4b_t const*>(input.get()),
                       operand, scale.get(), zero.get(), groups, 2, stream);

    const float expected[]{3.f, -3.f, 7.f, -2.f, 1.f, 13.f, -1.f, -3.f};
    float values[8];
    check(cudaMemcpy(values, output.get(), sizeof(values), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 8; ++i) assert(values[i] == expected[i]);
}
