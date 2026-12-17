/* demo-meta
{
  "id": "cutlass.gemm.mixed_input_conversion_mode",
  "learned": false,
  "title": "cutlass::detail::ConversionMode · 区分窄操作数的转换方式",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::detail::ConversionMode": "混合输入主循环用于选择直接转换、乘尺度、乘尺度后加零点的枚举。"
  },
  "knowledge_points": [
    "以窄值 3、尺度 2、零点 −1 为例，编译期分派分别得到 3、6、5。"
  ],
  "prerequisites": [],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using Mode = cutlass::detail::ConversionMode;

template<Mode mode>
constexpr float converted_value(float narrow, float scale, float zero) {
    if constexpr (mode == Mode::DirectConvert) {
        return narrow;
    } else if constexpr (mode == Mode::ConvertAndScale) {
        return narrow * scale;
    } else {
        static_assert(mode == Mode::ConvertAndScaleWithZero);
        return narrow * scale + zero;
    }
}

int main() {
    static_assert(converted_value<Mode::DirectConvert>(3, 2, -1) == 3);
    static_assert(converted_value<Mode::ConvertAndScale>(3, 2, -1) == 6);
    static_assert(converted_value<Mode::ConvertAndScaleWithZero>(3, 2, -1) == 5);
}
