/* demo-meta
{
  "id": "cutlass.gemm.scale_type",
  "learned": false,
  "title": "ScaleType · 控制尾处理是否读取 C",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "ScaleType": "为线程级线性组合选择缩放方式，决定是否需要 C 及其系数。"
  },
  "knowledge_points": [
    "用相同的累加值和缩放因子核对常规缩放、C 不乘 beta、只使用 alpha 和直接输出累加值。"
  ],
  "prerequisites": [
    "cutlass.gemm.linear_combination"
  ]
}
*/
#include <cassert>
#include <cutlass/epilogue/thread/linear_combination.h>

using cutlass::epilogue::thread::ScaleType;

template <ScaleType::Kind Scale>
using Operation = cutlass::epilogue::thread::LinearCombination<float, 1, float, float, Scale>;

int main() {
    using Scaled = Operation<ScaleType::Default>;
    using AddSource = Operation<ScaleType::NoBetaScaling>;
    using OnlyAlpha = Operation<ScaleType::OnlyAlphaScaling>;
    using Direct = Operation<ScaleType::Nothing>;

    const Scaled scaled(Scaled::Params{2.0f, 3.0f});
    const AddSource add_source(AddSource::Params{2.0f, 3.0f});
    const OnlyAlpha only_alpha(OnlyAlpha::Params{2.0f, 3.0f});
    const Direct direct(Direct::Params{2.0f, 3.0f});

    assert(scaled.is_source_needed() && scaled(5.0f, 7.0f) == 31.0f);
    assert(add_source.is_source_needed() && add_source(5.0f, 7.0f) == 17.0f);
    assert(!only_alpha.is_source_needed() && only_alpha(5.0f) == 10.0f);
    assert(!direct.is_source_needed() && direct(5.0f) == 5.0f);
}
