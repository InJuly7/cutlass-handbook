/* demo-meta
{
  "id": "cutlass.epilogue.round_to_nearest_pzo",
  "learned": false,
  "title": "FloatRoundStyle::round_to_nearest_pzo · 把转换后的零规整为正零",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FloatRoundStyle::round_to_nearest_pzo": "保留最近偶数舍入，同时把零结果的符号位清零。"
  },
  "knowledge_points": [
    "在主机端核对普通转换保留负零、PZO 规整为正零，负的非零值保持原数值。"
  ],
  "prerequisites": [
    "cutlass.epilogue.numeric_converter",
    "cutlass.epilogue.round_style",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cutlass/numeric_conversion.h>

int main() {
    using Round = cutlass::FloatRoundStyle;
    using Ordinary = cutlass::NumericConverter<cutlass::half_t, float, Round::round_to_nearest>;
    using PositiveZero = cutlass::NumericConverter<cutlass::half_t, float,
        cutlass::FloatRoundStyle::round_to_nearest_pzo>;
    assert(std::signbit(float(Ordinary{}(-0.f))));
    assert(!std::signbit(float(PositiveZero{}(-0.f))));
    assert(float(PositiveZero{}(-1.5f)) == -1.5f);
}
