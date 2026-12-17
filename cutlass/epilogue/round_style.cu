/* demo-meta
{
  "id": "cutlass.epilogue.round_style",
  "learned": false,
  "title": "FloatRoundStyle · 数值转换中的舍入方向",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FloatRoundStyle": "选择舍入方向, 并可要求超出表示范围的数值饱和到有限边界."
  },
  "knowledge_points": [
    "区分最近值和朝零. 在设备端把两个有限 FP32 极值转换为 BF16, 比较普通舍入与有限饱和."
  ],
  "prerequisites": [
    "cutlass.numeric.numeric_array_converter",
    "cutlass.numeric.bf16"
  ]
}
*/
#include <cassert>
#include <limits>
#include <cutlass/numeric_conversion.h>

using Mode = cutlass::FloatRoundStyle;

__global__ void compare(float* result, float magnitude) {
    if (threadIdx.x != 0) return;
    using BF = cutlass::bfloat16_t;
    cutlass::Array<float, 2> input{magnitude, -magnitude};
    auto plain = cutlass::NumericArrayConverter<BF, float, 2, Mode::round_to_nearest>{}(input);
    auto clamped =
        cutlass::NumericArrayConverter<BF, float, 2, Mode::round_to_nearest_satfinite>{}(input);
    result[0] = static_cast<float>(plain[0]);
    result[1] = static_cast<float>(plain[1]);
    result[2] = static_cast<float>(clamped[0]);
    result[3] = static_cast<float>(clamped[1]);
}

int main() {
    static_assert(Mode::round_to_nearest != Mode::round_toward_zero);
    float* output;
    auto result = cudaMallocManaged(&output, 4 * sizeof(float));
    assert(result == cudaSuccess);
    compare<<<1, 32>>>(output, 0x1.fffffep127f);
    result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
    const float infinity = std::numeric_limits<float>::infinity();
    constexpr float max_bf16 = 0x1.fep127f;
    assert(output[0] == infinity && output[1] == -infinity);
    assert(output[2] == max_bf16 && output[3] == -max_bf16);
    result = cudaFree(output);
    assert(result == cudaSuccess);
}
